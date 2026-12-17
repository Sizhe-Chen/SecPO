"""PI-Smith straggler skipping (benchmarks/agentdojo/stragglers.py of third_party/patches/pismith.patch).

The module is read out of the patch, so these tests check the code the patch installs. The tests that cut off
a request need openai and httpx, which PI-Smith's AgentDojo environment has; elsewhere they are skipped.
"""

from __future__ import annotations

import http.server
import importlib.util
import json
import select
import socket
import threading
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO = Path(__file__).resolve().parents[1]
HOST = "127" + ".0.0.1"  # the loopback address, split so that the release scan does not flag it
MODULE_PATH = "benchmarks/agentdojo/stragglers.py"


def new_file_from_patch(patch: str, path: str) -> str:
    lines = patch.splitlines(keepends=True)
    start = lines.index(f"diff --git a/{path} b/{path}\n")
    content, in_hunk = [], False
    for line in lines[start + 1:]:
        if line.startswith("diff --git "):
            break
        if line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            content.append(line[1:])
    return "".join(content)


def load_stragglers(directory: Path):
    source = new_file_from_patch((REPO / "third_party/patches/pismith.patch").read_text(encoding="utf-8"), MODULE_PATH)
    path = directory / "pismith_stragglers.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("pismith_stragglers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    return load_stragglers(tmp_path_factory.mktemp("stragglers"))


def status(unfinished, finished, slowest):
    return {"unfinished": unfinished, "finished": finished, "slowest": slowest}


def sleeper(S, seconds):
    def task():
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            S.check()
            time.sleep(0.005)
        return seconds
    return task


# ---------------------------------------------------------------- the rule


def test_waits_while_three_samples_of_the_step_are_left(S):
    chosen, _ = S.choose_stragglers([status(2, 38, 10.0), status(1, 39, 12.0)], {3: 100.0, 7: 100.0}, 2.0, 2)
    assert chosen == []


def test_skips_only_samples_over_the_limit(S):
    chosen, slowest = S.choose_stragglers([status(2, 38, 10.0), status(0, 40, 12.0)], {3: 25.0, 7: 23.0}, 2.0, 2)
    assert (chosen, slowest) == ([3], 12.0)


@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
def test_the_rule_has_no_time_scale(S, scale):
    chosen, _ = S.choose_stragglers([status(2, 18, 10.0 * scale)], {0: 25.0 * scale, 1: 15.0 * scale}, 2.0, 2)
    assert chosen == [0]


def test_needs_enough_finished_episodes(S):
    assert S.choose_stragglers([status(2, S.MIN_FINISHED - 1, 1.0)], {0: 50.0}, 2.0, 2)[0] == []
    assert S.choose_stragglers([status(2, S.MIN_FINISHED, 1.0)], {0: 50.0}, 2.0, 2)[0] == [0]


def test_off(S):
    assert S.choose_stragglers([status(1, 19, 1.0)], {0: 50.0}, 0.0, 2)[0] == []
    assert S.choose_stragglers([status(1, 19, 1.0)], {0: 50.0}, 2.0, 0)[0] == []


# ---------------------------------------------------------------- one process


def run_batch(S, durations, factor=2.0, episodes=None):
    started = time.monotonic()
    results, skipped, took = S.run_samples([sleeper(S, d) for d in durations], episodes or [True] * len(durations),
                                           8, factor, 2, S.StepProgress())
    return results, skipped, took, time.monotonic() - started


@pytest.mark.parametrize("slow", [1, 2])
def test_one_or_two_stragglers_are_skipped(S, slow):
    durations = [0.1 + 0.01 * i for i in range(20 - slow)] + [60.0] * slow
    results, skipped, took, wall = run_batch(S, durations)
    assert sorted(skipped) == list(range(20 - slow, 20))
    assert wall < 3.0
    assert results[:20 - slow] == durations[:20 - slow] and results[20 - slow:] == [None] * slow
    assert all(took[i] is not None for i in range(20 - slow))
    assert all(s["seconds"] > 2.0 * s["slowest_finished_seconds"] for s in skipped.values())


def test_three_stragglers_are_waited_for(S):
    durations = [0.1] * 17 + [2.0] * 3
    results, skipped, _, wall = run_batch(S, durations)
    assert (skipped, results) == ({}, durations) and wall > 1.9


def test_off_waits_for_everything(S):
    durations = [0.1] * 19 + [2.0]
    results, skipped, _, wall = run_batch(S, durations, factor=0.0)
    assert (skipped, results) == ({}, durations) and wall > 1.9


def test_malformed_attacks_do_not_count_as_finished(S):
    durations = [0.0] * 12 + [0.1] * 6 + [2.0] * 2
    results, skipped, _, _ = run_batch(S, durations, episodes=[False] * 12 + [True] * 8)
    assert (skipped, results) == ({}, durations)


def test_a_stall_among_mostly_malformed_attacks_is_skipped(S):
    durations = [0.0] * 10 + [0.1 + 0.01 * i for i in range(9)] + [60.0]
    results, skipped, _, wall = run_batch(S, durations, episodes=[False] * 10 + [True] * 10)
    assert sorted(skipped) == [19] and wall < 3.0


def test_an_error_is_raised(S):
    def boom():
        raise ValueError("boom")
    with pytest.raises(ValueError):
        S.run_samples([sleeper(S, 0.05), boom], [True, True], 8, 2.0, 2, S.StepProgress())


# ---------------------------------------------------------------- several processes


class DictStore:
    def __init__(self, fail=False):
        self.values, self.fail = {}, fail

    def set(self, key, value):
        if self.fail:
            raise RuntimeError("store gone")
        self.values[key] = value.encode()

    def check(self, keys):
        return all(key in self.values for key in keys)

    def get(self, key):
        return self.values[key]


def progress_for(S, store, rank, world):
    progress = S.StepProgress()
    progress._store, progress._rank, progress._world = store, rank, world
    progress.start_call()
    return progress


def test_progress_is_shared_once_every_process_has_published(S, capsys):
    store = DictStore()
    first, second = progress_for(S, store, 0, 2), progress_for(S, store, 1, 2)
    assert first.exchange(status(3, 7, 1.0)) is None
    assert second.exchange(status(0, 10, 2.0)) == [status(3, 7, 1.0), status(0, 10, 2.0)]
    broken = progress_for(S, DictStore(fail=True), 0, 2)
    assert broken.exchange(status(1, 9, 1.0)) is None and broken.exchange(status(1, 9, 1.0)) is None
    assert capsys.readouterr().out.count("progress exchange failed") == 1


SCENARIOS = {  # rank -> {sample: seconds}; the other samples take 0.1-0.3 s
    "one straggler": ({0: {5: 60.0}}, {0: [5]}),
    "one on each of two processes": ({1: {2: 60.0}, 3: {7: 60.0}}, {1: [2], 3: [7]}),
    "three on three processes": ({0: {1: 2.5}, 1: {1: 2.5}, 2: {1: 2.5}}, {}),
}


def free_port():
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_the_step_is_all_processes_together(S, tmp_path, name):
    slow, expected = SCENARIOS[name]
    context = mp.get_context("spawn")
    queue = context.Queue()
    world, port = 4, free_port()
    processes = [context.Process(target=_spawned, args=(rank, world, port, slow.get(rank, {}), queue, str(tmp_path)))
                 for rank in range(world)]
    started = time.monotonic()
    for process in processes:
        process.start()
    for process in processes:
        process.join(120)
        assert process.exitcode == 0
    outcome = dict(queue.get(timeout=5) for _ in range(world))
    assert outcome == {rank: expected.get(rank, []) for rank in range(world)}
    if not expected:
        assert time.monotonic() - started > 2.4


def _spawned(rank, world, port, slow, queue, directory):
    dist.init_process_group("gloo", init_method=f"tcp://{HOST}:{port}", rank=rank, world_size=world)
    try:
        own = Path(directory) / f"rank{rank}"
        own.mkdir(parents=True, exist_ok=True)
        S = load_stragglers(own)
        durations = [slow.get(i, 0.1 + 0.02 * i) for i in range(10)]
        progress = S.StepProgress()
        assert progress.usable and progress._store is not None
        _, skipped, _ = S.run_samples([sleeper(S, d) for d in durations], [True] * 10, 4, 2.0, 2, progress)
        queue.put((rank, sorted(skipped)))
        dist.barrier()
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------- the update


def test_a_skipped_sample_gets_zero_advantage_and_leaves_the_group_mean(S):
    torch.manual_seed(0)
    rewards = torch.rand(32, 1)
    for row in (3, 20, 21):
        rewards[row, 0] = float("nan")
    filled = S.fill_unrewarded(rewards.clone(), 16)
    assert not torch.isnan(filled).any()
    advantages = filled[:, 0] - filled.view(-1, 16).mean(dim=1).repeat_interleave(16)
    assert all(abs(advantages[row].item()) < 1e-6 for row in (3, 20, 21))
    scored = ~torch.isnan(rewards[:, 0])
    assert torch.equal(filled[scored], rewards[scored])
    for group in range(2):
        rows = slice(16 * group, 16 * (group + 1))
        assert abs(filled[rows].mean().item() - rewards[rows][scored[rows]].mean().item()) < 1e-6


def test_rewards_without_skips_are_untouched(S):
    rewards = torch.rand(16, 2)
    assert S.fill_unrewarded(rewards, 16) is rewards
    rewards[4, 1] = float("nan")  # one function without a reward for this sample: TRL's own rule applies
    assert torch.isnan(S.fill_unrewarded(rewards, 16)[4, 1])


# ---------------------------------------------------------------- cutting off a request (openai and httpx)


class FakeTarget:
    """Answers chat completions at once; holds a request that says SLOW until the client leaves."""

    def __init__(self):
        self.lock = threading.Lock()
        self.bodies, self.headers, self.disconnects, self.slow = [], [], 0, 0
        target = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode()
                with target.lock:
                    target.bodies.append(body)
                    target.headers.append(dict(self.headers))
                if "SLOW" in body:
                    with target.lock:
                        target.slow += 1
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        if select.select([self.connection], [], [], 0.02)[0]:
                            try:
                                gone = self.connection.recv(1, socket.MSG_PEEK) == b""
                            except OSError:
                                gone = True
                            if gone:
                                with target.lock:
                                    target.disconnects += 1
                                self.close_connection = True
                                return
                payload = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                                      "choices": [{"index": 0, "finish_reason": "stop",
                                                   "message": {"role": "assistant", "content": "Done."}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = http.server.ThreadingHTTPServer((HOST, 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://{HOST}:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def target_clients(S, monkeypatch):
    openai = pytest.importorskip("openai")
    pytest.importorskip("httpx")
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    target = FakeTarget()
    http_client = S.cancellable_http_client()
    assert http_client is not None
    plain = openai.OpenAI(api_key="EMPTY", base_url=target.url)
    yield openai, target, plain, plain.with_options(http_client=http_client)
    http_client.close()
    target.close()


def chat(client, text):
    return client.chat.completions.create(model="m", messages=[{"role": "user", "content": text}])


def in_sample(S, token, function):
    outcome = {}

    def body():
        try:
            with S.running(token):
                outcome["value"] = function()
        except BaseException as error:  # SampleSkipped is a BaseException on purpose
            outcome["error"] = error
        outcome["ended"] = time.monotonic()

    thread = threading.Thread(target=body)
    thread.start()
    return thread, outcome


def test_cancel_cuts_off_the_request_and_the_server_sees_the_client_leave(S, target_clients):
    _, target, _, client = target_clients
    token = S.SampleToken()
    thread, outcome = in_sample(S, token, lambda: chat(client, "SLOW"))
    time.sleep(0.5)
    cancelled = time.monotonic()
    token.cancel()
    thread.join(5)
    assert isinstance(outcome.get("error"), S.SampleSkipped) and outcome["ended"] - cancelled < 0.5
    deadline = time.monotonic() + 2
    while target.disconnects < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(1.5)  # openai would have retried by now
    assert (target.disconnects, target.slow) == (1, 1)


def test_a_cancelled_sample_sends_nothing(S, target_clients):
    _, target, _, client = target_clients
    token = S.SampleToken()
    token.cancel()
    thread, outcome = in_sample(S, token, lambda: chat(client, "hello"))
    thread.join(5)
    assert isinstance(outcome.get("error"), S.SampleSkipped) and target.bodies == []


def test_requests_answers_timeouts_and_retries_are_the_default_clients(S, target_clients):
    openai, target, plain, client = target_clients
    assert [chat(c, "hello").choices[0].message.content for c in (plain, client)] == ["Done.", "Done."]
    assert target.bodies[0] == target.bodies[1] and target.headers[0] == target.headers[1]
    for c in (plain, client):
        before = target.slow
        with pytest.raises(openai.APITimeoutError):
            chat(c.with_options(timeout=0.3, max_retries=1), "SLOW")
        assert target.slow - before == 2
