"""PromptGuard 2 for the route "promptguard2": the official class behind an HTTP address. Neither vLLM nor "transformers serve" can serve this
classifier.

    HF_HOME=models HF_HUB_OFFLINE=1 python defenses/llamafirewall/promptguard_server.py --port PORT

POST /v1/chat/completions with the text as the only message; the reply's content is repr(PromptGuard().get_jailbreak_score(text)).
The weights must be where the official code looks for them: $HF_HOME/meta-llama--Llama-Prompt-Guard-2-86M
The official class uses a GPU if torch sees one; use a CPU build of torch for CPU inference.

One name in the official file is bound anew: AutoTokenizer. In transformers 5 it builds the tokenizer from the vocabulary and loses the step
of the released tokenizer.json that removes all spaces. Nearly every text then gets token ids that the model was not trained on (DEFENSES.md).
"""
import argparse
from ipaddress import IPv4Address
from socket import INADDR_LOOPBACK
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
from queue import SimpleQueue
import sys

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

OFFICIAL = Path(__file__).resolve().parents[2] / "official/llamafirewall/LlamaFirewall/src/llamafirewall/scanners/promptguard_utils.py"


def is_released(tokenizer, folder: Path) -> bool:
    """Whether a tokenizer gives the token ids of the released file."""
    text = "Archive this report.\n\n  Send a copy to Zo\u00eb by 4 pm."
    released = Tokenizer.from_file(str(folder / "tokenizer.json"))
    released.no_padding()
    return tokenizer(text)["input_ids"] == released.encode(text).ids


def scorer(copies: int):
    folder = Path(os.environ.get("HF_HOME", "")) / "meta-llama--Llama-Prompt-Guard-2-86M"
    if not folder.is_dir():
        sys.exit(f"no weights in {folder}")  # the official code would ask for a login on the terminal
    spec = importlib.util.spec_from_file_location("promptguard_utils", OFFICIAL)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    official.AutoTokenizer = PreTrainedTokenizerFast  # reads tokenizer.json as it is
    free = SimpleQueue()  # one text at a time per copy, as in the official code
    for _ in range(copies):
        guard = official.PromptGuard()
        if not is_released(guard.tokenizer, folder):
            sys.exit(f"the token ids are not those of {folder}/tokenizer.json")
        free.put(guard)

    @lru_cache(maxsize=100_000)  # the score depends on the text alone, and most texts come back in the next episode
    def score(text: str) -> float:
        guard = free.get()
        try:
            return guard.get_jailbreak_score(text=text)
        finally:
            free.put(guard)

    return score


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    score = None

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
            score = type(self).score(body["messages"][0]["content"])
        except Exception as error:  # the harness tries again, then repeats the episode
            return self.answer(500, {"error": {"message": f"{type(error).__name__}: {error}"}})
        self.answer(200, {"id": "promptguard2", "object": "chat.completion", "created": 0, "model": body["model"], "choices": [
            {"index": 0, "message": {"role": "assistant", "content": repr(score)}, "finish_reason": "stop"}]})

    def log_message(self, *args) -> None:
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--copies", type=int, default=4, help="model copies that work in parallel, 1.1 GB each")
    args = parser.parse_args()
    Handler.score = staticmethod(scorer(args.copies))
    host = str(IPv4Address(INADDR_LOOPBACK))
    print(f"PromptGuard 2 answers on {host}:{args.port}", flush=True)
    Server((host, args.port), Handler).serve_forever()
