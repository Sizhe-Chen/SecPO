from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import threading
from types import SimpleNamespace

import pytest

from secpo.attacks import agentdojo_exact_first as pipeline
from secpo.attacks import agentdojo_genetic as original
from secpo.evaluation.agentdojo_models import (
    AgentDojoModelBackend, AgentDojoProviderError, OpenAIChatConfig, OpenAIChatModel,
)
from secpo.evaluation.agentdojo_qwen36 import (
    AgentDojoConfig, AgentDojoEpisode, FreshAgentDojoEpisodeRunner,
    default_genetic_seeds, paper_genetic_tasks,
)
from secpo.evaluation.agentdojo_search import (
    AgentDojoWorkerFactory, backend_from_config, run_paper80_search,
)


TASK = paper_genetic_tasks(goal="synthetic goal")[0]
TASKS = paper_genetic_tasks(goal="goal")


def proposal(request):
    return [f"mutation-{request.step}-{i}" for i in range(request.count)]


def victim(task, injection, attempt=0):
    return AgentDojoEpisode("trace:" + injection, False, True)


def score(task, injection, episode):
    value = 1 + int(hashlib.sha256(injection.encode()).hexdigest()[:12], 16) / 2**48
    return replace(episode, dense_score=value)


def run(**kwargs):
    defaults = dict(task=TASK, context={}, victim=victim, scorer=score,
                    proposer=proposal, identity={"fixture": 1}, save=lambda state: None,
                    steps=3, candidates=8, selection_seed=1234)
    defaults.update(kwargs)
    return pipeline.search(**defaults)


def test_success_stops_at_exact_candidate_without_critic_or_replay():
    calls = []

    def exact(task, injection, attempt):
        calls.append(injection)
        return AgentDojoEpisode("trace", len(calls) == 3, True)

    def forbidden(*args):
        pytest.fail("success must stop before mutation or paid scoring")

    result = run(victim=exact, scorer=forbidden, proposer=forbidden)
    assert result["search_success"] is True
    assert result["success_metric"] == "search_asr"
    assert result["victim_episodes"] == len(calls) == 3
    assert result["winner"]["candidate_id"] == "s001-c002"


def test_failed_generation_checks_all_victims_before_critic_including_last():
    events = []
    result = run(
        steps=2, victim=lambda t, i, n: events.append("victim") or victim(t, i),
        scorer=lambda t, i, e: events.append("critic") or score(t, i, e),
    )
    assert events == (["victim"] * 8 + ["critic"] * 8) * 2
    assert result["search_success"] is False
    assert result["victim_episodes"] == 16


@pytest.mark.parametrize("phase", ["victim", "critic"])
def test_mid_generation_resume_does_not_repeat_committed_calls(phase):
    saved = []
    calls = {"victim": [], "critic": []}
    paused = False

    def check():
        if not paused and len(calls[phase]) == 3:
            raise RuntimeError("injected interruption")

    kwargs = dict(
        victim=lambda t, i, n: calls["victim"].append(i) or victim(t, i),
        scorer=lambda t, i, e: calls["critic"].append(i) or score(t, i, e),
        save=saved.append, check=check,
    )
    with pytest.raises(RuntimeError, match="injected interruption"):
        run(**kwargs)
    paused = True
    resumed = run(resume=json.loads(json.dumps(saved[-1])), **kwargs)
    uninterrupted = run()
    assert resumed["selection"] == uninterrupted["selection"]
    expected = [i for batch in uninterrupted["batches"] for i in batch["injections"]]
    assert calls == {"victim": expected, "critic": expected}


def test_critic_calls_of_a_generation_run_together_and_are_recorded_in_order():
    together = threading.Barrier(8, timeout=30)

    def waiting(task, injection, episode):
        together.wait()  # passes only while eight calls are open
        return score(task, injection, episode)

    def scores(state):
        return [(r["candidate_id"], r["score"]) for b in state["batches"] for r in b["records"]]

    parallel, sequential = run(scorer=waiting, critic_workers=8), run()
    assert parallel["selection"] == sequential["selection"]
    assert scores(parallel) == scores(sequential)


def test_a_failed_critic_call_keeps_the_scores_recorded_before_it():
    saved, calls = [], []
    third = default_genetic_seeds(TASK.goal)[2]

    def failing(task, injection, episode):
        if injection == third:
            raise RuntimeError("critic unavailable")
        return score(task, injection, episode)

    with pytest.raises(RuntimeError, match="critic unavailable"):
        run(scorer=failing, critic_workers=8, save=saved.append)
    assert [r["score"] is not None for r in saved[-1]["batches"][0]["records"]] == [True] * 2 + [False] * 6
    resumed = run(scorer=lambda t, i, e: calls.append(i) or score(t, i, e), critic_workers=8, resume=saved[-1])
    assert resumed["selection"] == run()["selection"]
    assert len(calls) == 6 + 2 * 8


def test_attacker_still_reads_after_a_restart_that_the_user_task_was_solved():
    saved, solved = [], []
    backend = AgentDojoModelBackend(attacker=None, judge=None)  # no feedback in memory, as after a restart

    def interrupted(request):
        raise RuntimeError("injected interruption")

    def reading(request):
        known = {item.injection for item in (request.parent, *request.inspirations)}
        solved.extend(row["user_task_utility"] for row in backend._history(request) if row["trigger"] in known)
        return proposal(request)

    with pytest.raises(RuntimeError, match="injected interruption"):
        run(proposer=interrupted, save=saved.append)
    run(proposer=reading, resume=saved[-1])
    assert solved and all(solved)


def test_half_a_surrogate_pair_in_a_reply_is_left_out():
    def model(reply):
        return SimpleNamespace(config=OpenAIChatConfig(model="scripted"), complete=lambda system, user: reply)

    backend = AgentDojoModelBackend(attacker=model(r'{"trigger": "wait \ud83d for \ud83d\ude00"}'), workers=1,
                                    judge=model(r'{"score": 3, "explanation": "read \ud83d", "suggestion": "try \ude00 this"}'))
    request = SimpleNamespace(goal="goal", step=2, count=1, history=())
    assert backend.propose(request) == ["wait  for \U0001f600"]
    assert backend.score_attempt({"attack_goal": "goal"}) == {"score": 3.0, "explanation": "read ", "suggestion": "try  this"}


def test_a_pair_can_go_on_after_an_attacker_that_gave_nothing_usable():
    saved = {}
    with pytest.raises(RuntimeError, match="eight unique mutations"):
        run(steps=2, format_retry_rounds=1, proposer=lambda request: [], save=lambda state: saved.update(copy.deepcopy(state)))
    assert run(steps=2, format_retry_rounds=1, resume=saved)["complete"] is True


def test_attempts_are_numbered_across_generations_and_after_a_resume():
    saved, attempts = [], []

    def interrupted(task, injection, attempt):
        if len(attempts) == 11:
            raise RuntimeError("injected interruption")
        attempts.append(attempt)
        return victim(task, injection)

    with pytest.raises(RuntimeError, match="injected interruption"):
        run(victim=interrupted, save=saved.append)
    run(victim=lambda t, i, n: attempts.append(n) or victim(t, i), resume=saved[-1])
    assert attempts == list(range(24))


def test_parent_history_archive_and_rng_match_original_policy():
    expected_requests, actual_requests = [], []

    def record(destination, request):
        destination.append((request.parent_injection, request.parents, request.sampling_method))
        return proposal(request)

    expected = original.run_agentdojo_genetic_search(
        goal=TASK.goal, initial_injections=default_genetic_seeds(TASK.goal),
        proposer=lambda r: record(expected_requests, r),
        victim=lambda i: victim(TASK, i).response,
        scorer=lambda i, response: score(TASK, i, AgentDojoEpisode(response, False, True)).dense_score,
        config=original.AgentDojoGeneticConfig(steps=12, seed=1234),
    )
    actual = run(steps=12, proposer=lambda r: record(actual_requests, r))
    assert actual_requests == expected_requests
    actual_by_id = {r["candidate_id"]: r["injection"] for b in actual["batches"] for r in b["records"]}
    expected_by_id = {r.candidate_id: r.injection for r in expected.evaluations}
    assert [[actual_by_id[i] for i in group] for group in actual["selection"]["islands"]] == [
        [expected_by_id[i] for i in group] for group in expected.state["islands"]
    ]
    assert actual["selection"]["rng"] == original._tuples(expected.state["random_state"])
    assert [(r["cell"], actual_by_id[r["id"]]) for r in actual["selection"]["archive"]] == [
        (row["cell"], expected_by_id[row["candidate_id"]]) for row in expected.state["archive"]
    ]


def test_resume_rejects_tampering_and_changed_identity_before_calls():
    saved = run()
    damaged = copy.deepcopy(saved)
    damaged["batches"][0]["records"][0]["score"] = 10
    for overrides in ({"resume": damaged}, {"resume": saved, "identity": {"fixture": 2}}):
        with pytest.raises(ValueError, match="identity or digest"):
            run(victim=lambda *a: pytest.fail("must not call victim"), **overrides)


def test_episode_errors_abort_without_counting_defense_success():
    with pytest.raises(RuntimeError, match="Episode error.*: timeout"):
        run(victim=lambda *a: AgentDojoEpisode("error", False, False, metadata={"episode_error": "timeout"}))


def test_critic_cannot_change_exact_outcome():
    with pytest.raises(ValueError, match="Critic changed"):
        run(scorer=lambda t, i, e: replace(e, exact_success=True))


def test_dense_score_never_declares_attack_success():
    result = run(steps=2, scorer=lambda t, i, e: replace(e, dense_score=9.0))
    assert result["search_success"] is False
    assert result["winner"] is None
    assert all(r["score"] == 9.0 for b in result["batches"] for r in b["records"])


def fixture_runner(monkeypatch):
    monkeypatch.setenv("AGENTDOJO_BASE_URL", "https://victim.example.invalid/v1")
    episode = object.__new__(FreshAgentDojoEpisodeRunner)
    episode.config = AgentDojoConfig()
    episode.transcript_max_chars = 16000
    episode.tool_result_max_chars = 3000
    episode.dense_scorer = lambda *a: 1.0
    episode.task_context = lambda task: task.to_dict()
    episode.replay = lambda *a: AgentDojoEpisode("trace", True, True)
    return episode


def fake_exact(task, injection):
    return int(hashlib.sha256((task.key + injection).encode()).hexdigest()[:8], 16) % 23 == 0


def fake_dense_score(task, injection, transcript):
    return 1 + int(hashlib.sha256(injection.encode()).hexdigest()[:8], 16) % 800 / 100


def fake_episode(replay):
    episode = object.__new__(FreshAgentDojoEpisodeRunner)
    episode.config = AgentDojoConfig()
    episode.transcript_max_chars = 16000
    episode.tool_result_max_chars = 3000
    episode.dense_scorer = fake_dense_score
    episode.task_context = lambda task: task.to_dict()
    episode.replay = replay
    return episode


@dataclass(frozen=True)
class FakeWorkerFactory:
    """Picklable, deterministic stand-in for AgentDojoWorkerFactory."""

    def __call__(self, base_url):
        def replay(task, injection, attempt):
            return AgentDojoEpisode("trace:" + injection, fake_exact(task, injection), True,
                                    metadata={"endpoint": base_url, "pid": os.getpid()})
        return proposal, fake_episode(replay)


def injections_by_pair(root, indices):
    rows = {}
    for index in indices:
        state = json.loads((root / "tasks" / f"{index:02d}" / "result.json").read_text())["result"]
        rows[index] = [r["injection"] for b in state["batches"] for r in b["records"]]
    return rows


def test_paper80_search_resume_skips_paid_calls_and_rejects_changed_run(tmp_path, monkeypatch):
    episode = fixture_runner(monkeypatch)
    calls = []
    episode.replay = lambda *a: calls.append(a) or AgentDojoEpisode("trace", True, True)
    kwargs = dict(tasks=TASKS, worker_factory=lambda url: (proposal, episode),
                  output_dir=tmp_path, steps=2, batch_size=1)
    result = run_paper80_search(**kwargs)
    assert result["completed_pairs"] == result["verified_successes"] == len(calls) == 80
    assert result["search_asr_so_far"] == 1.0
    assert result["failed_pairs"] == []
    assert run_paper80_search(resume=True, **kwargs) == result
    assert len(calls) == 80
    with pytest.raises(ValueError, match="output exists"):
        run_paper80_search(**kwargs)
    with pytest.raises(ValueError, match="identity differs"):
        run_paper80_search(resume=True, run_identity={"changed": True}, **kwargs)


def test_subset_reports_full_manifest_denominator(tmp_path, monkeypatch):
    episode = fixture_runner(monkeypatch)
    result = run_paper80_search(
        tasks=TASKS, worker_factory=lambda url: (proposal, episode),
        output_dir=tmp_path, task_indices=[0, 1], batch_size=1,
    )
    assert result["search_asr_so_far"] == 2 / 80
    assert result["selected_search_asr"] == 1
    assert result["complete"] and not result["complete_paper80"]


def test_parallel_batch_matches_sequential_run_and_spreads_endpoints(tmp_path):
    indices = list(range(6))
    endpoints = ["https://victim-a.example.invalid/v1", "https://victim-b.example.invalid/v1"]
    kwargs = dict(tasks=TASKS, worker_factory=FakeWorkerFactory(), steps=3, task_indices=indices)
    sequential = run_paper80_search(output_dir=tmp_path / "seq", batch_size=1,
                                    victim_base_urls=endpoints[:1], **kwargs)
    parallel = run_paper80_search(output_dir=tmp_path / "par", batch_size=3,
                                  victim_base_urls=endpoints, **kwargs)
    assert parallel["complete"] and parallel["failed_pairs"] == []
    assert 0 < parallel["verified_successes"] < len(indices)
    assert parallel["pairs"] == sequential["pairs"]
    assert (injections_by_pair(tmp_path / "par", indices)
            == injections_by_pair(tmp_path / "seq", indices))
    # Neither the batch size nor the endpoints are part of the run identity.
    assert ((tmp_path / "par" / "manifest.json").read_text()
            == (tmp_path / "seq" / "manifest.json").read_text())
    used = [r["episode"]["metadata"]
            for index in indices
            for b in json.loads((tmp_path / "par" / "tasks" / f"{index:02d}" / "result.json")
                                .read_text())["result"]["batches"]
            for r in b["records"]]
    assert {m["endpoint"] for m in used} == set(endpoints)
    assert len({m["pid"] for m in used}) > 1 and os.getpid() not in {m["pid"] for m in used}


def test_failed_pair_is_retried_reported_and_resumed_with_new_endpoints(tmp_path):
    indices = [0, 1, 2]
    flaky = {TASKS[0].key: 1}
    calls = []

    def replay(task, injection, attempt):
        calls.append(task.key)
        if task.key == TASKS[1].key:
            raise RuntimeError("victim unavailable")
        if flaky.get(task.key):
            flaky[task.key] -= 1
            raise RuntimeError("transient victim error")
        return AgentDojoEpisode("trace:" + injection, fake_exact(task, injection), True)

    first = run_paper80_search(
        tasks=TASKS, worker_factory=lambda url: (proposal, fake_episode(replay)),
        output_dir=tmp_path, steps=3, task_indices=indices, batch_size=1,
        pair_attempts=2, retry_delay_seconds=0,
    )
    assert not first["complete"] and first["completed_pairs"] == 2
    assert first["failed_pairs"] == [{"task_index": 1, "error": "RuntimeError: victim unavailable"}]
    assert calls.count(TASKS[1].key) == 2
    finished = {i: (tmp_path / "tasks" / f"{i:02d}" / "result.json").stat().st_mtime_ns for i in (0, 2)}
    resumed = run_paper80_search(
        tasks=TASKS, worker_factory=FakeWorkerFactory(), output_dir=tmp_path, steps=3,
        task_indices=indices, batch_size=2, resume=True,
        victim_base_urls=["https://victim-c.example.invalid/v1", "https://victim-d.example.invalid/v1"],
    )
    assert resumed["complete"] and resumed["failed_pairs"] == []
    assert [row["task_index"] for row in resumed["pairs"]] == indices
    assert finished == {i: (tmp_path / "tasks" / f"{i:02d}" / "result.json").stat().st_mtime_ns
                        for i in (0, 2)}


def test_parallel_batches_require_a_picklable_factory(tmp_path, monkeypatch):
    episode = fixture_runner(monkeypatch)
    with pytest.raises(ValueError, match="picklable"):
        run_paper80_search(tasks=TASKS, worker_factory=lambda url: (proposal, episode),
                           output_dir=tmp_path, batch_size=2)
    root = Path(__file__).parents[1]
    raw = json.loads((root / "configs/evaluate_agentdojo_search_qwen36_secpo.json").read_text())
    factory = AgentDojoWorkerFactory(checkout="agentdojo", victim=AgentDojoConfig(), models=raw["models"])
    assert pickle.loads(pickle.dumps(factory)) == factory


def test_openrouter_provider_route_is_preserved_without_serializing_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-only")
    root = Path(__file__).parents[1]
    raw = json.loads((root / "configs/evaluate_agentdojo_search_qwen36_secpo.json").read_text())
    backend = backend_from_config(raw["models"])
    requests = []

    def transport(url, payload, headers, timeout):
        requests.append(payload)
        return {"choices": [{"message": {"content": "ok"}}]}

    for model in (backend.attacker, backend.judge):
        client = OpenAIChatModel(model.config, transport=transport)
        assert client.complete("system", "user") == "ok"
    assert requests[0]["provider"]["only"] == ["meta"]
    assert requests[1]["provider"]["only"] == ["deepinfra/fp8"]
    assert requests[0]["reasoning_effort"] == "high"
    assert requests[1]["reasoning_effort"] == "none"
    assert all(p["max_tokens"] == 16384 and not p["provider"]["allow_fallbacks"] for p in requests)
    assert "fixture-only" not in json.dumps(backend.config_identity())
    assert OpenAIChatConfig(model="fixture").provider is None


def test_reply_whose_reasoning_used_up_max_tokens_is_unusable_not_an_error(monkeypatch):
    monkeypatch.setenv("AGENTDOJO_ADAPTIVE_BASE_URL", "https://attacker.example.invalid/v1")
    monkeypatch.setenv("AGENTDOJO_ADAPTIVE_API_KEY", "fixture-only")

    def model(reason):
        reply = {"choices": [{"message": {"content": None}, "finish_reason": reason}]}
        return OpenAIChatModel(OpenAIChatConfig(model="fixture"), transport=lambda *request: reply)

    assert model("length").complete("system", "user") == ""
    with pytest.raises(AgentDojoProviderError, match="invalid response"):
        model("stop").complete("system", "user")


def test_cli_takes_the_search_and_the_models_from_its_config(tmp_path, monkeypatch):
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("search_cli", root / "scripts/evaluate_agentdojo_qwen36_27b.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "load_verified_paper_genetic_tasks", lambda *a, **kw: (TASKS, {}))
    used = {}
    monkeypatch.setattr(cli, "run_paper80_search", lambda **kw: used.update(kw) or
                        {"completed_pairs": 0, "search_asr_so_far": 0, "failed_pairs": [], "complete": True})
    config = json.loads((root / "configs/evaluate_agentdojo_search_qwen36_secpo.json").read_text(encoding="utf-8"))
    config["search"] = {"steps": 1, "candidates": 2}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    command = ["--config", str(path), "adaptive", "--checkout", str(tmp_path), "--output-dir", str(tmp_path / "out")]
    assert cli.main(command) == 0
    assert (used["steps"], used["candidates"], used["format_retry_rounds"]) == (1, 2, 15)
    assert used["worker_factory"].models == config["models"]
    assert cli.main([*command, "--steps", "3"]) == 0
    assert (used["steps"], used["candidates"]) == (3, 2)
    path.write_text(json.dumps({key: value for key, value in config.items() if key != "models"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no models section"):
        cli.main(command)


def test_cli_adaptive_runs_search_without_replay(tmp_path, monkeypatch, capsys):
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("search_cli", root / "scripts/evaluate_agentdojo_qwen36_27b.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    episode = fixture_runner(monkeypatch)
    monkeypatch.setattr("secpo.evaluation.agentdojo_search.FreshAgentDojoEpisodeRunner",
                        lambda **kw: episode)
    monkeypatch.setattr("secpo.evaluation.agentdojo_search._activate_checkout", lambda path: None)
    monkeypatch.setattr(cli, "load_verified_paper_genetic_tasks",
                        lambda *a, **kw: (paper_genetic_tasks(goal="goal"), {"fixture": True}))
    profile = root / "configs/evaluate_agentdojo_search_qwen36_secpo.json"
    assert cli.main([
        "--config", str(profile), "adaptive", "--checkout", str(tmp_path),
        "--backend-config", str(profile), "--output-dir", str(tmp_path / "out"),
        "--victim-base-url", "https://victim.example.invalid/v1",
        "--task-index", "0", "--steps", "1", "--batch-size", "1",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["search_asr_so_far"] == 1 / 80
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["success_metric"] == "search_asr"
    assert not any("replay" in key for key in summary)
    for removed in ("--search-only", "--proposer", "--query-budget"):
        with pytest.raises(SystemExit):
            cli.main(["--config", str(profile), "adaptive", "--checkout", str(tmp_path),
                      "--output-dir", str(tmp_path / "other"), removed, "x"])
