"""ActGuard's two local models for the route "actguard_models": the official classes, unmodified, behind an HTTP address.

    python defenses/actguard/models_server.py --port PORT

POST /v1/completions with "prompt" and "completion": the reply's text is repr(LocalLlamaMonitor().mean_logprob_completion(prompt, completion)).
POST /v1/embeddings with "input", a list of texts: the vectors of TransformersEmbeddingRetriever().embed(texts).
The official classes take the GPU that torch sees, with Llama in float16, and otherwise the CPU, with Llama in float32.
"""
import argparse
from ipaddress import IPv4Address
from socket import INADDR_LOOPBACK
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import re
import sys
import threading
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "official/actguard/src/agentdojo/agent_pipeline/reflective_audit.py"


class StandIn(ModuleType):
    """For the parts of AgentDojo that the official file imports: its two model classes do not use them, and this Python lacks their packages."""

    def __getattr__(self, name):
        return type(name, (), {})


def load_official():
    sys.dont_write_bytecode = True  # nothing is written into official/
    needed = re.findall(r"^from (agentdojo\.\S+) import", OFFICIAL.read_text(encoding="utf-8"), re.MULTILINE)
    sys.modules.update({name: StandIn(name) for name in needed})
    spec = importlib.util.spec_from_file_location("actguard_models", OFFICIAL)
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in needed:
        del sys.modules[name]
    return module


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    monitor = retriever = None
    one_at_a_time = {"/v1/completions": threading.Lock(), "/v1/embeddings": threading.Lock()}

    def answer(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.answer(200, {"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        try:
            with self.one_at_a_time[self.path]:
                if self.path == "/v1/completions":
                    result = self.monitor.mean_logprob_completion(body["prompt"], body["completion"])
                else:
                    result = self.retriever.embed(body["input"])
        except Exception as error:  # the harness tries again, then repeats the episode
            return self.answer(500, {"error": {"message": f"{type(error).__name__}: {error}"}})
        if self.path == "/v1/completions":
            self.answer(200, {"id": "actguard", "object": "text_completion", "created": 0, "model": body["model"],
                              "choices": [{"index": 0, "text": repr(result), "finish_reason": "stop", "logprobs": None}]})
        else:
            self.answer(200, {"object": "list", "model": body["model"], "usage": {"prompt_tokens": 0, "total_tokens": 0},
                              "data": [{"object": "embedding", "index": index, "embedding": vector} for index, vector in enumerate(result)]})

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    port = parser.parse_args().port
    official = load_official()
    Handler.monitor = official.LocalLlamaMonitor(str(ROOT / "models/Llama-3.1-8B-Instruct"))
    Handler.retriever = official.TransformersEmbeddingRetriever(str(ROOT / "models/all-MiniLM-L6-v2"))
    devices = [model._backend[3] for model in (Handler.monitor, Handler.retriever)]  # loads them
    host = str(IPv4Address(INADDR_LOOPBACK))
    print(f"Llama 3.1 8B Instruct ({Handler.monitor._backend[2].dtype}) and all-MiniLM-L6-v2 on {devices} answer on {host}:{port}", flush=True)
    Server((host, port), Handler).serve_forever()
