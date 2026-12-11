from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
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
import argparse, http.server, json, os
parser = argparse.ArgumentParser()
parser.add_argument("--host")
parser.add_argument("--port", type=int)
parser.add_argument("--tensor-parallel-size")
parser.add_argument("--model")
args, _ = parser.parse_known_args()

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"model": args.model, "gpus": os.environ["CUDA_VISIBLE_DEVICES"],
                           "tensor_parallel_size": args.tensor_parallel_size}).encode()
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *values):
        pass

http.server.HTTPServer((args.host, args.port), Handler).serve_forever()
'''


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
    package = tmp_path / "fake" / "vllm" / "entrypoints" / "openai"
    package.mkdir(parents=True)
    for directory in (package, package.parent, package.parent.parent):
        (directory / "__init__.py").write_text("")
    (package / "api_server.py").write_text(FAKE_SERVER)
    with socket.socket() as sock:
        sock.bind(("", 0))
        base_port = sock.getsockname()[1]
    environment = {**os.environ, "PYTHONPATH": str(tmp_path / "fake")}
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
