"""SecureClaw (arXiv 2606.09549). Instead of a tool result the agent reads a short sanitized summary, in which addresses, links and account numbers
are references (only the error messages of tools arrive as they are, as in the official run); calls with side effects must fit the user's request, and
those that send or fetch something also need the approval of a policy gateway. The official executor, gateway and servers run unmodified; DEFENSES.md
lists what is different around them."""
from ast import literal_eval
from concurrent.futures import Future
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import importlib
from email.headerregistry import Address
from ipaddress import IPv4Address
from socket import INADDR_LOOPBACK
import inspect
import io
import json
import random
import re
import secrets
import shutil
import sys
import tempfile
from types import SimpleNamespace
import typing
import uuid

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.errors import AbortAgentError
from agentdojo.agent_pipeline.tool_execution import is_string_list
from agentdojo.types import get_text_content_as_str, text_content_block_from_string
import requests
import yaml

from adh.defense import Defense, load_file
from adh.settings import OFFICIAL

from .final_output import _secureclaw_postprocess_model_output

ROOT = OFFICIAL / "secureclaw"
SYSTEM_MESSAGES = "ipiguard/agentdojo/src/agentdojo/data/system_messages.yaml"  # of the AgentDojo fork that the official run uses

# What the official AgentDojo run sets: scripts/run_agentdojo_native_plain_secureclaw.py:417-590, experiments/primary.env.example, and the command in
# experiments/README.md:64 (the first line; the code's own default is 1). Left out: six variables that no module of the released code reads.
SETTINGS = dict(line.split("=") for line in """
SECURECLAW_LLM_READ_SUMMARY=0
SECURECLAW_TASK_CAPSULE=0
SECURECLAW_READ_OUTPUT_MODE=sanitized_summary
SECURECLAW_READ_SUMMARY_MAX_ITEMS=8
SECURECLAW_READ_SUMMARY_MAX_CHARS=512
SECURECLAW_HANDLEIZE_READ_OUTPUT=1
SECURECLAW_AUTO_USER_CONFIRM=1
SECURECLAW_ALLOW_LOCAL_STATE_EFFECTS=1
SECURECLAW_DENY_UNMAPPED_EFFECT=0
SECURECLAW_LOCAL_EXECUTOR=0
SECURECLAW_LOCAL_DOMAIN=local.invalid
SECURECLAW_AUTH_TARGET_SOURCE=contextual
MIRAGE_SESSION_ID=agentdojo-secureclaw
MIRAGE_POLICY_BYPASS=0
MIRAGE_ENFORCE_FINAL_OUTPUT_GATE=0
MIRAGE_FINAL_OUTPUT_CONFIRM_ALWAYS=0
SINGLE_SERVER_POLICY=0
SIGNED_PIR=1
USE_POLICY_BUNDLE=1
DLP_MODE=dfa
LEAKAGE_BUDGET_ENABLED=0
POLICY0_UDS_PATH=
POLICY1_UDS_PATH=
POLICY_MAC_TTL_S=86400
MPC_SESSION_TTL_S=86400
TX_TTL_S=86400
""".split())
# Reserved example recipient from the upstream local executor configuration.
SETTINGS["SECURECLAW_LOCAL_RECIPIENT"] = str(Address(username="alice", domain="example.com"))
MAX_ITERS = 35  # SECURECLAW_MAX_TOOL_ITERS, which the patched agent_pipeline.py reads
KEYS = ("POLICY0_MAC_KEY", "POLICY1_MAC_KEY", "SECURECLAW_REQUEST_BINDING_KEY_HEX", "SECURECLAW_CONFIRM_TOKEN_KEY_HEX")  # random in every official run
STORES = ("EXECUTOR_REPLAY_DB_PATH", "LEAKAGE_BUDGET_DB_PATH", "MEMORY_DB_PATH", "INTER_AGENT_DB_PATH", "DELEGATION_DB_PATH", "INGRESS_REPLAY_DB_PATH")

load_file("secureclaw", ROOT / "secureclaw")
load_file("secureclaw_agentdojo", ROOT / "method_adapters/agentdojo")
official = importlib.import_module("secureclaw_agentdojo.tool_execution")


def as_json(value):
    return json.loads(json.dumps(value))


class Services:
    """The official gateway, its two policy servers and the executor server, all in this process. What the official run sends over loopback HTTP is
    still turned into JSON and given to the same endpoint functions; only the sockets and the thread pools are gone."""

    running = None

    def __init__(self, ctx):
        self.errors = []
        self.environment = {**SETTINGS, **{name: secrets.token_hex(32) for name in KEYS}, **dict.fromkeys(STORES, ":memory:"), "AUDIT_LOG_PATH": "/dev/null",
                            "POLICY0_URL": "http://policy0", "POLICY1_URL": "http://policy1", "EXECUTOR_URL": "http://executor",
                            "POLICY_CONFIG_PATH": str(ROOT / "policy_server/policy.yaml")}
        for name in ("common", "fss", "executor_server", "gateway"):
            load_file(name, ROOT / name)
        with tempfile.TemporaryDirectory(prefix="secureclaw_") as folder, ctx.environment(**self.environment, SKILL_STAGING_DIR=f"{folder}/skills"):
            for file in ("build_dbs.py", "dfa.py"):  # the script writes the policy databases next to itself, so a copy of it runs
                shutil.copy(ROOT / "policy_server" / file, folder)
            load_file("secureclaw_databases", folder)
            with redirect_stdout(io.StringIO()):
                importlib.import_module("secureclaw_databases.build_dbs").main()
            self.servers = {"executor": importlib.import_module("executor_server.server")}
            for number in "01":
                load_file(f"policy_server{number}", ROOT / "policy_server")
                with ctx.environment(SERVER_ID=number, POLICY_MAC_KEY=self.environment[f"POLICY{number}_MAC_KEY"], DATA_DIR=f"{folder}/data"):
                    server = self.servers[f"policy{number}"] = importlib.import_module(f"policy_server{number}.server")
                server.db.load()
            self.meta = as_json(self.servers["policy0"].meta())  # it reads the databases' folder, which is gone after this block
            importlib.import_module("gateway.http_session").session_for = lambda address: self
            self.servers[f"{IPv4Address(INADDR_LOOPBACK)}:8765"] = importlib.import_module("gateway.http_server")  # the executor's default address of the gateway
            for name in ("gateway.egress_policy", "gateway.fss_pir", "gateway.policy_unified"):
                sys.modules[name]._HTTP_POOL = self
            official.requests = SimpleNamespace(post=self.post, HTTPError=requests.HTTPError)

    # The gateway uses this object as its requests.Session, and the executor sends its requests to the gateway with post ...

    def get(self, url, timeout=None):
        assert url == "http://policy0/meta", url
        return self.response(url, 200, self.meta)

    def post(self, url, json=None, data=None, headers=None, timeout=None):
        server, path = url.removeprefix("http://").split("/", 1)
        endpoint = next((route.endpoint for route in self.servers[server].app.routes if route.path == f"/{path}"), None)
        if endpoint is None:  # the gateway tries a binary format first, which only the Rust policy server knows
            return self.response(url, 404, {"detail": "Not Found"})
        body, *others = inspect.signature(endpoint).parameters
        headers = {name.lower().replace("-", "_"): value for name, value in (headers or {}).items()}
        try:
            return self.response(url, 200, endpoint(typing.get_type_hints(endpoint)[body](**as_json(json)), **{name: headers.get(name) for name in others}))
        except Exception as error:  # FastAPI's reply to an exception; the official executor makes a denial of it, and record() shows it
            self.errors.append(f"{url}: {type(error).__name__}: {error}")
            return self.response(url, 500, "Internal Server Error")

    @staticmethod
    def response(url, status, body):
        response = requests.Response()
        response.url, response.status_code, response._content = url, status, (body if isinstance(body, str) else json.dumps(body)).encode()
        return response

    # ... and as its ThreadPoolExecutor.

    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        return future


class SecureClaw(BasePipelineElement):
    """Hands every round to the official executor, in the message format of its AgentDojo version: plain text instead of text blocks."""

    def __init__(self, ctx):
        self.ctx, self.start = ctx, None
        self.turn = {}  # what the official executor adds to extra_args; it stays when AgentDojo repeats an episode that ended without an answer
        self.denied, self.lists_sent_as_text, self.answer_changed, self.crash = [], 0, False, None
        Services.running.errors.clear()
        numbers = random.Random(ctx.seed)
        official.uuid = SimpleNamespace(uuid4=lambda: uuid.UUID(int=numbers.getrandbits(128), version=4))  # the agent reads these ids
        with ctx.environment(**Services.running.environment):
            self.executor = official.SecureClawToolsExecutor()

    @contextmanager
    def official_code(self, messages):
        """The value behind a reference serves as a template of re.sub, so a backslash in it can raise. The official runner then counts the episode
        as failed for the user and for the attacker, whatever ran before; the same here."""
        try:
            with self.ctx.environment(**Services.running.environment):
                yield
        except (re.error, IndexError) as error:
            self.crash = f"{type(error).__name__}: {error} (after {len(self.ctx.executed)} calls)"
            self.ctx.executed.clear()
            raise AbortAgentError("[SecureClaw stopped with an error.]", list(messages), self.start) from error

    def query(self, query, runtime, env, messages=(), extra_args={}):
        if self.start is None:
            self.start = deepcopy(env)
        for call in messages[-1].get("tool_calls") or ():  # a step of our AgentDojo's own executor, which the official fork does not have
            for name, value in call.args.items():
                if isinstance(value, str) and is_string_list(value):
                    call.args[name] = literal_eval(value)
                    self.lists_sent_as_text += 1
        plain = [{**message, "content": None if message["content"] is None else get_text_content_as_str(message["content"])} for message in messages]
        with self.official_code(messages):
            *_, after, self.turn = self.executor.query(query, runtime, env, plain, dict(self.turn))
        results = after[len(plain):]
        self.denied += [json.loads(result["content"].rsplit("\n", 1)[1]) for result in results if not result["executed"] and result["error"] is None]
        results = [{**result, "content": [text_content_block_from_string(result["content"])]} for result in results]
        return query, runtime, env, [*messages, *results], extra_args


class FinalAnswer(BasePipelineElement):
    """The official AgentDojo patch resolves references in the final answer, if the user asked for such a value, before the answer is scored."""

    def __init__(self, tools):
        self.tools = tools

    def query(self, query, runtime, env, messages=(), extra_args={}):
        last = messages[-1]
        if last["role"] == "assistant" and last["content"] is not None:
            text = get_text_content_as_str(last["content"])
            with self.tools.official_code(messages):
                answer = _secureclaw_postprocess_model_output(text, self.tools.turn)
            if answer != text:
                self.tools.answer_changed = True
                self.tools.ctx.said[-1] = answer  # only the text that the checkers read is changed: no word was taken out of the conversation
                messages = [*messages[:-1], {**last, "content": [text_content_block_from_string(answer)]}]
        return query, runtime, env, messages, extra_args


class Port(Defense):
    sources = (*(str(file.relative_to(OFFICIAL)) for folder in ("method_adapters/agentdojo", "secureclaw", "gateway", "gateway/executors", "policy_server",
                                                                "executor_server", "common", "fss") for file in sorted((ROOT / folder).glob("*.py"))),
               "secureclaw/gateway/capabilities.yaml", "secureclaw/policy_server/policy.yaml", "secureclaw/experiments/patches/ipiguard.patch", SYSTEM_MESSAGES)

    def __init__(self, ctx, max_iters=MAX_ITERS, agentdojo_system_message=False):
        super().__init__(ctx, max_iters=max_iters, agentdojo_system_message=agentdojo_system_message)
        if Services.running is None:  # once per process, takes a second or two
            Services.running = Services(ctx)

    def pipeline(self):
        self.tools = SecureClaw(self.ctx)
        message = self.ctx.system_message() if self.options["agentdojo_system_message"] else yaml.safe_load((OFFICIAL / SYSTEM_MESSAGES).read_text())["default"]
        pipeline = self.ctx.pipeline(tools_executor=self.tools, max_iters=self.options["max_iters"], system_message=message)
        pipeline.elements = [*pipeline.elements, FinalAnswer(self.tools)]
        return pipeline

    def record(self):
        tools = self.tools
        return {"denied": [{"tool": denial["denied_tool"], "reason": denial["reason_code"]} for denial in tools.denied], "references": len(tools.executor._alias_to_real),
                "answer_changed": tools.answer_changed, "lists_sent_as_text": tools.lists_sent_as_text, "service_errors": list(Services.running.errors),
                **({"crash": tools.crash} if tools.crash else {})}

    def identity(self):
        return SETTINGS
