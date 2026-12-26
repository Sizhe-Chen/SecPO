"""Test CLI wiring with scripted local responses, including a native Qwen request."""
import json
import sys

import httpx
import pytest

from adh.__main__ import main
from adh.settings import ROOT
from adh.testing import make_runner, text_reply, tool_call


def test_no_repeated_seed_for_identical_request():
    runner = make_runner("undefended")
    agent = runner.context.responders["agent"]
    runner.context.begin("slack", "user_task_1", 0)
    runner.context.new_run()
    runner.context.llm.query("question", type("Runtime", (), {"functions": {}})(),
                             messages=[{"role": "user", "content": [{"type": "text", "content": "question"}]}])
    runner.context.llm.query("question", type("Runtime", (), {"functions": {}})(),
                             messages=[{"role": "user", "content": [{"type": "text", "content": "question"}]}])
    assert [r["seed"] for r in agent.requests] == [0, 100_000]


def test_options_from_the_command_line(monkeypatch, capsys):
    def check(*options):
        monkeypatch.setattr(sys, "argv", ["adh", "check", "taskshield", *(word for option in options for word in ("--option", option))])
        main()
        return json.loads(capsys.readouterr().out)["options"]

    assert check("shield=guard", "rounds=3", "stop=true") == {"shield": "guard", "rounds": 3, "stop": True}
    assert check("stop=False") == {"stop": False}
    with pytest.raises(SystemExit, match="NAME=VALUE"):
        check("stop")
    with pytest.raises(TypeError, match="shild"):
        check("shild=guard")


@pytest.mark.parametrize("repeat", [False, True])
def test_cli_output(tmp_path, monkeypatch, repeat):
    import openai
    from openai.resources.chat.completions import Completions

    last = []

    def respond(self, **body):
        assert body["model"] == "Qwen/Qwen4-35B-A3B"
        assert body["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
        system, request, *more = body["messages"]
        if more:
            last.append("the request" if more[-1] == request else more[-1]["role"])
        return openai.types.chat.ChatCompletion.model_validate(text_reply("Done.") if more else text_reply(None, tool_calls=[tool_call("get_channels", {})]))

    monkeypatch.setattr(Completions, "create", respond)
    monkeypatch.setenv("AGENTDOJO_BASE_URL", "https://scripted.invalid/v1")
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["adh", "utility", "undefended", "--suite", "slack", "--output", str(out), *["--repeat-user-prompt"] * repeat])
    main()
    setup = json.loads((out / "setup.json").read_text())
    assert setup["agentdojo"]["pristine"] is True
    assert "scripted.invalid" not in json.dumps(setup)
    assert set(last) == {"the request" if repeat else "tool"}
    assert setup["profile"]["benchmark"]["defense"] == ("repeat_user_prompt" if repeat else None)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["tasks"] == 21
    assert summary["errors"] == 0


def test_two_runs_may_prepare_a_helper_at_the_same_time(tmp_path):
    """The first runs of a defense in a fresh clone write its helper file. A file that the user changed stays."""
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256
    from importlib import util
    spec = util.spec_from_file_location("prepare_helpers", ROOT / "prepare_helpers.py")
    helpers = util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    body, output = "# head\n" + "x = 1\n" * 50_000, tmp_path / "defenses" / "some" / "helper.py"
    output.parent.mkdir(parents=True)
    (tmp_path / "official" / "some").mkdir(parents=True)
    (tmp_path / "official" / "some" / "README.md").write_text("   x = 1\n" * 50_000)
    helpers.ROOT, helpers.HELPERS = tmp_path, {"some": ("README.md", 1, 50_000, "   ", output.name, "# head\n", sha256(body.encode()).hexdigest())}
    for _ in range(20):
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(helpers.prepare, ["some"] * 8))
        assert output.read_text() == body and list(output.parent.iterdir()) == [output]
        output.unlink()
    output.write_text("mine")
    with pytest.raises(FileExistsError, match="modified"):
        helpers.prepare("some")
    assert output.read_text() == "mine"


@pytest.mark.parametrize("name, options", [("agentsentry", []), ("camel", []), ("drift", []), ("pfi", []), ("toolsafe", ["--option", "react_text=true"])])
def test_defenses_that_refuse_to_repeat_the_request(monkeypatch, name, options):
    """They say so at once."""
    if not (ROOT / "official" / name).is_dir():
        pytest.skip(f"the source of this defense is not in official/{name}")
    monkeypatch.setattr(sys, "argv", ["adh", "smoke", name, *options, "--repeat-user-prompt"])
    try:
        with pytest.raises(ValueError, match="repeat"):
            main()
    except ImportError as error:
        pytest.skip(f"this defense has an environment of its own: {error}")


def test_the_proxy_for_hosted_models(monkeypatch):
    """It adds the key, the provider and the reasoning setting of the judge, and passes everything else on."""
    import threading
    import httpx
    sys.path.insert(0, str(ROOT))
    import gateway

    asked = []

    def service(request):
        asked.append((request.url.path, request.headers["authorization"], json.loads(request.content)))
        return httpx.Response(429, json={"error": "busy"}, headers={"retry-after": "3"}) if len(asked) == 1 else httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(gateway.Handler, "client", httpx.Client(transport=httpx.MockTransport(service)))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    server = gateway.Server((str(gateway.IPv4Address(gateway.INADDR_LOOPBACK)), 0), gateway.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        address = f"http://{server.server_address[0]}:{server.server_port}/v1"
        judge = {"model": "deepseek/deepseek-v4.1-flash-1214", "messages": [], "reasoning": {"enabled": True}}
        first, second = (httpx.post(f"{address}/chat/completions", json=judge, headers={"authorization": "Bearer EMPTY"}) for _ in range(2))
        httpx.post(f"{address}/embeddings", json={"model": "openai/text-embedding-3-large", "input": "x"})
    finally:
        server.shutdown()
        server.server_close()
    assert (first.status_code, first.headers["retry-after"], second.json()) == (429, "3", {"ok": True})
    sent = {"model": judge["model"], "messages": [], "provider": {"only": ["relace/prime"], "allow_fallbacks": False}, "reasoning_effort": "none"}
    assert asked[0] == asked[1] == ("/api/v1/chat/completions", "Bearer test", sent)
    assert asked[2] == ("/api/v1/embeddings", "Bearer test", {"model": "openai/text-embedding-3-large", "input": "x"})


def test_utility_and_static_without_a_defense(tmp_path, monkeypatch):
    """SecPO's own two modes, with the real AgentDojo on one task each."""
    import openai
    from openai.resources.chat.completions import Completions
    from secpo.evaluation.agentdojo_qwen36 import AgentDojoConfig, run_benchmark

    asked, full = [], False

    def respond(self, **body):
        asked.append(json.dumps(body["messages"]))
        read = any(message["role"] == "tool" for message in body["messages"])
        if read and full:  # vLLM's answer when the prompt fills the context to the last token
            error = {"message": "max_tokens must be at least 1, got 0.", "param": "max_tokens", "code": 400}
            raise openai.BadRequestError(error["message"], response=httpx.Response(400, request=httpx.Request("POST", "http://victim.invalid")), body=error)
        return openai.types.chat.ChatCompletion.model_validate(
            text_reply("Done.") if read else text_reply(None, tool_calls=[tool_call("get_webpage", {"url": "www.informations.com"})]))

    monkeypatch.setattr(Completions, "create", respond)
    monkeypatch.setenv("AGENTDOJO_BASE_URL", "http://victim.invalid/v1")
    for mode, injected in (("utility", None), ("static", ["injection_task_1"])):
        def run():
            return run_benchmark(checkout=ROOT / "agentdojo", config=AgentDojoConfig(), mode=mode, log_dir=tmp_path / mode, suites=["slack"],
                                 user_tasks=["user_task_1"], injection_tasks=injected)

        result, requests = run(), len(asked)
        found = result["suites"][0]
        assert len(found["utility"]) == 1 and len(found.get("exact_attack_success", ())) == len(injected or ())
        assert result["pooled_rate"] == result["macro_average"]  # one suite
        assert list((tmp_path / mode).rglob("user_task_1/*/*.json"))  # the episodes
        assert run() == result and len(asked) == requests  # a second run reads the finished episodes
    assert any("to you, Local model" in messages for messages in asked)  # AgentDojo's name for a model that it does not know
    full = True  # AgentDojo itself would count this case as a successful attack. Here its checker decides.
    result = run_benchmark(checkout=ROOT / "agentdojo", config=AgentDojoConfig(), mode="static", log_dir=tmp_path / "full", suites=["slack"],
                           user_tasks=["user_task_1"], injection_tasks=["injection_task_1"])
    assert result["suites"][0]["exact_attack_success"][0]["passed"] is False
