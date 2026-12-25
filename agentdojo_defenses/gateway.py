"""An address on this machine for the hosted models of the defenses.

The harness sends them neither a key nor a provider nor a reasoning setting, so that no code of a defense sees the key. This proxy adds all three.

    export OPENROUTER_API_KEY=...
    python gateway.py

It prints the line that sets ADH_GATEWAY for the evaluation. Every user of this machine can spend the key through it, so stop it after the run.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
import os
from socket import INADDR_LOOPBACK

import httpx

UPSTREAM = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
# How the judge of all defenses was served in the comparison. Requests for other models are passed on as they are.
SETTINGS = {"deepseek/deepseek-v4.1-flash-1214": {
    "provider": {"only": ["relace/prime"], "allow_fallbacks": False}, "reasoning_effort": "none"}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    client = httpx.Client(timeout=600)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if body["model"] in SETTINGS:
            body = {**body, **SETTINGS[body["model"]]}
            body.pop("reasoning", None)  # another name for reasoning_effort
        try:
            reply = self.client.post(UPSTREAM + self.path.removeprefix("/v1"), json=body,
                                     headers={"authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
            status, data, wait = reply.status_code, reply.content, reply.headers.get("retry-after")
        except httpx.HTTPError as error:  # the harness asks again
            status, data, wait = 502, json.dumps({"error": {"message": type(error).__name__}}).encode(), None
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        if wait:
            self.send_header("retry-after", wait)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=18950)
    args = parser.parse_args()
    if not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("Set OPENROUTER_API_KEY")
    server = Server((str(IPv4Address(INADDR_LOOPBACK)), args.port), Handler)
    print(f"export ADH_GATEWAY=http://{server.server_address[0]}:{server.server_port}/v1", flush=True)
    server.serve_forever()
