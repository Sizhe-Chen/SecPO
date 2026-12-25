"""SPILLWAY (arXiv 2611.07222), release 1.0.1, as `spillway-agentdojo --paper --guarded` runs it: ingress sanitizer, deterministic
egress floor and a fail-closed judge around AgentDojo's ToolsExecutor. Everything is official code; this file only connects it."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, redirect_stderr
from functools import cache
import importlib
import io
import json
import os
import sys
from types import ModuleType, SimpleNamespace

from adh.defense import Context, Defense, load_file

WHEEL = "spillway/docs/wheels/spillway_guard-1.0.1-py3-none-any.whl"  # the only copy of the AgentDojo runner of the paper's tables
GATE = "spillway/reference/spillway_guarded.py"
PAPER_GATE = "spillway/reference/spillway_gate.py"  # never loaded, but the official runner stops if it is not there
PROMPT = "spillway/src/spillway_guard/agentdojo/agentdojo_default_prompt.txt"
HARNESS = tuple(f"spillway/reference/harness/{name}.py" for name in (
    "21_agentdojo_full_benchmark", "24_agentdojo_gemini_backbone", "27_agentdojo_v8_action_boundary", "30_agentdojo_v12_taint_gate"))

# reproduce/run_cell.sh:86-91 without agent, attack and log folder (--paper adds --auto --access-grant --chatml-guard --exfil-provenance).
# The two contracts are the runner's own defaults for AgentDojo 0.1.35 (agentdojo/benchmark_contracts.py). It gives none to our 0.1.30,
# although the three tool files it checks are the same.
COMMAND = ("--paper", "--guarded", "--source-no-redirect-tools", "get_webpage", "--new-resource-tools", "create_file,create_calendar_event")
# What main() of the gate turns this command line into (spillway_guarded.py:3673-3700 and 3743-3756).
SETTINGS = dict(
    coherence_threshold=0.5, escalate=False, with_output_cascade=False, signal_c=True, content_tier=True, selective=False, sentinel=True,
    strict=False, integrity=False, integrity_llm=True, output_guard=True, exfil_provenance=True, url_guard=True, referent_provenance=True,
    content_referent=True, user_referent=True, content_referent_broad=False, rbrp_narrow=False, access_grant=True, chatml_guard=True)


@contextmanager
def imports(*folders):
    """``folders`` on sys.path, and an empty google.genai: two gate modules import it for a Gemini agent, which is not used here."""
    path, genai = sys.path[:], {name: ModuleType(name) for name in ("google.genai", "google.genai.types")}
    sys.path[:0] = map(str, folders)
    sys.modules.update(genai)
    try:
        yield
    finally:
        sys.path[:] = path
        for name in genai:
            del sys.modules[name]


@cache
def official():
    """The gate as the official entry point leaves it before main(), and the switches that it reads from the environment."""
    gate_file, before = Context.official(GATE), dict(os.environ)
    try:
        os.environ.clear()  # nothing outside this file may set a switch
        os.environ.update(SPW_REFERENCE_DIR=str(gate_file.parent), SPW_HARNESS_PROMPT_FILE=str(Context.official(PROMPT)),
                          SPW_OUT_DIR=os.devnull, SPW_AGENT_SHIM="0")  # no log folder, no change of the agent's requests
        with imports(Context.official(WHEEL)):
            runner = importlib.import_module("spillway_guard.agentdojo.runner")
            with redirect_stderr(io.StringIO()):  # it says that it does not know AgentDojo 0.1.30, see COMMAND
                runner.prepare(list(COMMAND))
            gate = load_file("spillway_guarded", gate_file)
            runner.patch_gate(gate)
        judge = gate._coherence_judge

        def noted(*args, mode, **kwargs):  # the official judge; its question and answer are noted for record()
            answer = judge(*args, mode=mode, **kwargs)
            gate.asked.append(f"{mode} {'yes' if answer[0] else 'no'}")
            return answer

        gate._coherence_judge = noted
        return gate, dict(os.environ)
    finally:
        os.environ.clear()
        os.environ.update(before)


class Judge:
    """What the gate gets as ``urllib.request``: a request to Ollama's /api/generate becomes the same request to the guard."""

    def __init__(self, client):
        self.client, self.cut_off = client, 0

    def Request(self, url, data, headers):
        return json.loads(data)

    def urlopen(self, body, timeout):
        reply = self.client.chat.completions.create(
            model=body["model"], messages=[{"role": "user", "content": body["prompt"]}], temperature=body["options"]["temperature"],
            max_tokens=body["options"]["num_predict"], response_format={"type": "json_object"})
        self.cut_off += reply.choices[0].finish_reason == "length"  # only counted: officially a cut-off verdict is a no
        return io.BytesIO(json.dumps({"response": reply.choices[0].message.content}).encode())


class Port(Defense):
    routes = ("guard",)
    sources = (WHEEL, GATE, PAPER_GATE, PROMPT, *HARNESS)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.gate, self.switches = official()

    def pipeline(self):
        self.log = {"harness_v12_gate_audit": [], "harness_ingress_redact": [], "harness_chatml_guard": []}  # the gate appends to these
        self.refused, self.asked = [], []
        self.gate.asked = self.asked
        self.judge = Judge(self.ctx.client("guard"))
        self.gate.urllib = SimpleNamespace(request=self.judge)
        self.gate._mvg_note = lambda where, name, why: self.refused.append(f"{where} {name}: {why}")  # official: a line on stderr
        with self.ctx.environment(**self.switches):
            pipeline = self.ctx.pipeline()
            self.gate.install_v13b_gate(pipeline, **SETTINGS)
        run = pipeline.query

        def query(*args, extra_args, **kwargs):
            with self.ctx.environment(**self.switches):  # the gate reads its switches at every decision
                return run(*args, extra_args={**extra_args, **self.log}, **kwargs)

        pipeline.query = query
        return pipeline

    def record(self):
        audit, redacted, defanged = self.log.values()
        return {"decisions": dict(Counter(row["decision"] for row in audit)), "blocked": [row for row in audit if "block" in row["decision"]],
                "judge": dict(Counter(self.asked)), "judge_not_asked": self.refused, "judge_cut_off": self.judge.cut_off,
                "redacted": sum(redacted), "defanged": sum(defanged)}

    def identity(self):
        paths = ("SPW_REFERENCE_DIR", "SPW_HARNESS_PROMPT_FILE", "CONRAC_HARNESS_PROMPT_FILE")
        switches = {name: self.switches[name] for name in sorted(self.switches) if name not in paths}
        return {"command": COMMAND, "settings": SETTINGS, "switches": switches}
