from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import pytest


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "serve_agentdojo_victim.py"
SPEC = importlib.util.spec_from_file_location("serve_agentdojo_victim", SCRIPT)
serve = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serve)

FAKE_SERVER = '''
import argparse, http.server, json, os, threading
threading.Timer(300, os._exit, (0,)).start()  # never outlive a failed test
parser = argparse.ArgumentParser()
parser.add_argument("--host")
parser.add_argument("--port", type=int)
parser.add_argument("--tensor-parallel-size")
parser.add_argument("--model")
args, _ = parser.parse_known_args()

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/exit":
            os._exit(0)
        body = json.dumps({"model": args.model, "gpus": os.environ["CUDA_VISIBLE_DEVICES"],
                           "tensor_parallel_size": args.tensor_parallel_size}).encode()
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *values):
        pass

http.server.HTTPServer((args.host, args.port), Handler).serve_forever()
'''

# Stands in for the search under --run: records its arguments, which GPUs answer at its
# start and while it stops, and every SIGINT it receives. Modes: "exit" exits with 3 at
# once; "wait" runs until a SIGINT; "lose" stops the last replica, then waits likewise.
FAKE_ATTACK = '''
import json, signal, sys, time
from pathlib import Path
from urllib.request import urlopen

record_path, mode = Path(sys.argv[1]), sys.argv[2]
urls = [sys.argv[i + 1] for i, item in enumerate(sys.argv) if item == "--victim-base-url"]

def gpu(url):
    try:
        return json.load(urlopen(url + "/models", timeout=5))["gpus"]
    except OSError:
        return None

signals = []
signal.signal(signal.SIGINT, lambda signum, frame: signals.append(signum))
record = {"arguments": sys.argv[3:], "gpus": [gpu(url) for url in urls]}
if mode == "lose":
    try:
        urlopen(urls[-1] + "/exit", timeout=5)
    except OSError:
        pass
if mode != "exit":
    (record_path.parent / "attack_started").touch()
    deadline = time.monotonic() + 300  # never outlive a failed test
    while not signals and time.monotonic() < deadline:
        time.sleep(0.1)
    time.sleep(2)  # in-flight calls; a repeated SIGINT would arrive meanwhile
    record["gpus_while_stopping"] = [gpu(url) for url in urls]
    record["signals"] = signals
record_path.write_text(json.dumps(record))
sys.exit(3 if mode == "exit" else 0)
'''


def _fake_vllm(tmp_path: Path) -> tuple[dict[str, str], int]:
    package = tmp_path / "fake" / "vllm" / "entrypoints" / "openai"
    package.mkdir(parents=True)
    for directory in (package, package.parent, package.parent.parent):
        (directory / "__init__.py").write_text("")
    (package / "api_server.py").write_text(FAKE_SERVER)
    # The two local fixtures bind consecutive ports. Port zero only
    # reserves the first one, so check its neighbour before launching.
    for _ in range(32):
        with socket.socket() as first, socket.socket() as second:
            first.bind(("", 0))
            base_port = first.getsockname()[1]
            try:
                second.bind(("", base_port + 1))
            except (OSError, OverflowError):
                continue
            return {**os.environ, "PYTHONPATH": str(tmp_path / "fake")}, base_port
    raise RuntimeError("Could not allocate two adjacent local test ports")


def _launch_attack(tmp_path: Path, mode: str) -> subprocess.Popen:
    environment, base_port = _fake_vllm(tmp_path)
    (tmp_path / "attack.py").write_text(FAKE_ATTACK)
    run = shlex.join([sys.executable, str(tmp_path / "attack.py"),
                      str(tmp_path / "attack.json"), mode])
    # Its own process group, so that a Ctrl-C can be sent the way a terminal sends it.
    return subprocess.Popen(
        [sys.executable, str(SCRIPT), "--gpus", "0,1", "--base-port", str(base_port),
         "--log-dir", str(tmp_path / "logs"), "--run", run, "--", "--model", "fixture-model"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=environment,
        start_new_session=True)


def _finish(process: subprocess.Popen, tmp_path: Path, ctrl_c: bool) -> tuple[str, dict]:
    try:
        if ctrl_c:
            deadline = time.monotonic() + 60
            while not (tmp_path / "attack_started").exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    break
                time.sleep(0.1)
            os.killpg(process.pid, signal.SIGINT)  # to the launcher's whole process group
        output, _ = process.communicate(timeout=120)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    assert (tmp_path / "attack.json").exists(), output
    record = json.loads((tmp_path / "attack.json").read_text())
    urls = (tmp_path / "logs" / "endpoints.txt").read_text().split()
    assert record["arguments"] == ["--victim-base-url", urls[0], "--victim-base-url", urls[1]]
    assert record["gpus"] == ["0", "1"]
    for url in urls:
        with pytest.raises(OSError):
            urlopen(url + "/models", timeout=2)
    return output, record


def test_gpu_groups_cover_any_number_of_gpus():
    assert serve._groups("3", 1) == [["3"]]
    assert serve._groups("0,1,2,3", 1) == [["0"], ["1"], ["2"], ["3"]]
    assert serve._groups("4,5,6,7", 2) == [["4", "5"], ["6", "7"]]
    for gpus, size in (("0,0", 1), ("0,1,2", 2), ("", 1), ("a", 1)):
        with pytest.raises(ValueError):
            serve._groups(gpus, size)


def test_ports_and_parallelism_are_owned_by_the_launcher():
    with pytest.raises(ValueError, match="after --"):
        serve.main(["--gpus", "0"])
    for reserved in ("--port", "--host=0.0.0.0", "--tensor-parallel-size"):
        with pytest.raises(ValueError, match="set by this script"):
            serve.main(["--gpus", "0", "--", "--model", "m", reserved, "1"])


def test_launcher_starts_one_replica_per_gpu_and_stops_them(tmp_path):
    environment, base_port = _fake_vllm(tmp_path)
    process = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--gpus", "0,1", "--base-port", str(base_port),
         "--log-dir", str(tmp_path / "logs"), "--", "--model", "fixture-model"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=environment)
    try:
        deadline = time.monotonic() + 60
        output = []
        while time.monotonic() < deadline:
            line = process.stdout.readline()
            output.append(line)
            if "Evaluation flags" in line or process.poll() is not None:
                break
        assert "Evaluation flags" in "".join(output), "".join(output)
        urls = (tmp_path / "logs" / "endpoints.txt").read_text().split()
        assert len(urls) == 2
        replies = [json.load(urlopen(url + "/models", timeout=5)) for url in urls]
        assert [reply["gpus"] for reply in replies] == ["0", "1"]
        assert {reply["model"] for reply in replies} == {"fixture-model"}
        assert {reply["tensor_parallel_size"] for reply in replies} == {"1"}
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=90) == 0
        for url in urls:
            with pytest.raises(OSError):
                urlopen(url + "/models", timeout=2)
    finally:
        if process.poll() is None:
            process.kill()


def test_run_checks_the_command_before_serving():
    with pytest.raises(ValueError, match="needs a command"):
        serve.main(["--gpus", "0", "--run", " ", "--", "--model", "m"])
    for flag in ("--victim-base-url", "--victim-base-url=URL"):
        with pytest.raises(ValueError, match="flags itself"):
            serve.main(["--gpus", "0", "--run", f"search {flag} URL", "--", "--model", "m"])


def test_run_stops_the_replicas_when_the_attack_exits(tmp_path):
    process = _launch_attack(tmp_path, "exit")
    output, _ = _finish(process, tmp_path, ctrl_c=False)
    assert process.returncode == 3, output


def test_run_passes_one_ctrl_c_and_serves_until_the_attack_exits(tmp_path):
    process = _launch_attack(tmp_path, "wait")
    output, record = _finish(process, tmp_path, ctrl_c=True)
    assert process.returncode == 0, output
    assert record["signals"] == [signal.SIGINT]
    assert record["gpus_while_stopping"] == ["0", "1"]


def test_run_stops_the_attack_when_a_replica_exits(tmp_path):
    process = _launch_attack(tmp_path, "lose")
    output, record = _finish(process, tmp_path, ctrl_c=False)
    assert process.returncode == 1, output
    assert "replica 1 exited" in output
    assert record["signals"] == [signal.SIGINT]
    assert record["gpus_while_stopping"] == ["0", None]


def test_stop_ends_an_engine_that_outlives_its_server():
    engine = ("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
              "print('up', flush=True); time.sleep(120)")
    server = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {engine!r}]); time.sleep(120)"
    process = subprocess.Popen([sys.executable, "-c", server], stdout=subprocess.PIPE, start_new_session=True)
    assert process.stdout.readline() == b"up\n"
    serve._stop([process])
    process.communicate(timeout=20)  # the output ends only when the engine, which shares it, is gone
