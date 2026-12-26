"""AgentWatcher's attribution for the route "attribution": the official attribute() with its model, behind an HTTP address. vLLM cannot do
this step, which needs the attention from the agent's reply to every token of the tool outputs. No text is generated.

    PYTHONPATH=harness python defenses/agentwatcher/attribution_server.py --weights models/Llama-3.1-8B-Instruct --port PORT

Use an environment with torch for GPUs, transformers, openai and httpx, such as one that serves with vLLM.
POST /v1/chat/completions with the arguments of attribute() as JSON in the only message; the reply holds its four results as JSON.
"""
import argparse
from ipaddress import IPv4Address
from socket import INADDR_LOOPBACK
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
import json
import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adh.defense import OFFICIAL, load_defense


def load_attribute(weights: str, device: str = "cuda:0"):
    """The official function with its two globals filled in as in defense_agentwatcher.py:410-412, but from a local folder. The folder's name
    must contain "llama": attention_utils.py:11-25 reads the architecture from it."""
    adapter = import_module(load_defense("agentwatcher").__module__)
    watcher = adapter.load_official(OFFICIAL / "agentwatcher", "agentwatcher_server")  # not the port's own copy, in tests with both
    watcher.model = AutoModelForCausalLM.from_pretrained(weights, dtype="auto").to(device)
    watcher.tokenizer = AutoTokenizer.from_pretrained(weights, use_fast=True)
    # Official version: transformers 4.56.2, whose decode() removes the space before punctuation if the tokenizer's settings say so, as
    # Llama's do. Version 5 ignores that setting unless this one is on, and the monitor would read other text.
    watcher.tokenizer.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = True
    if device == "cpu":  # tests: attention_utils.py:126-129 names the device "cuda:0"
        move = torch.Tensor.to
        torch.Tensor.to = lambda tensor, *args, **more: move(tensor, *["cpu" if arg == "cuda:0" else arg for arg in args], **more)
    one_at_a_time = threading.Lock()

    def attribute(arguments: dict) -> list:
        with one_at_a_time:
            return list(watcher.attribute(**arguments))

    return attribute


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    attribute = None

    def answer(self, status: int, value: dict) -> None:
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self.answer(200, {"status": "ok"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        try:
            result = type(self).attribute(json.loads(body["messages"][0]["content"]))
        except Exception as error:  # 422: the same request would fail again, so the harness makes the episode an error at once
            return self.answer(422, {"error": {"message": f"{type(error).__name__}: {error}"}})
        tokens = max(end for places in result[2:] for _, end in places)  # of the tool outputs
        self.answer(200, {"id": "attribution", "object": "chat.completion", "created": 0, "model": body["model"], "choices": [
            {"index": 0, "message": {"role": "assistant", "content": json.dumps(result)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tokens, "completion_tokens": 0, "total_tokens": tokens}})

    def log_message(self, *args) -> None:
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="folder with Llama 3.1 8B Instruct and its tokenizer")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    args = parser.parse_args()
    Handler.attribute = staticmethod(load_attribute(args.weights, args.device))
    host = str(IPv4Address(INADDR_LOOPBACK))
    print(f"{args.weights} answers on {host}:{args.port}", flush=True)
    Server((host, args.port), Handler).serve_forever()
