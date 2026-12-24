"""Test CLI wiring with scripted local responses, including a native Qwen request."""
import json
import sys

from adh.__main__ import main
from adh.testing import make_runner, text_reply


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


def test_cli_output(tmp_path, monkeypatch):
    import openai
    from openai.resources.chat.completions import Completions

    def respond(self, **body):
        assert body["model"] == "Qwen/Qwen4-35B-A3B"
        assert body["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
        return openai.types.chat.ChatCompletion.model_validate(text_reply("Done."))

    monkeypatch.setattr(Completions, "create", respond)
    monkeypatch.setenv("AGENTDOJO_BASE_URL", "https://scripted.invalid/v1")
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["adh", "utility", "undefended", "--suite", "slack", "--output", str(out)])
    main()
    setup = json.loads((out / "setup.json").read_text())
    assert setup["agentdojo"]["pristine"] is True
    assert "scripted.invalid" not in json.dumps(setup)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["tasks"] == 21
    assert summary["errors"] == 0
