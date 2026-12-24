"""ROPE: Routed Origin Policy Enforcement (arXiv 2608.27496). The official policy code around AgentDojo's standard agent; see DEFENSES.md.

ROPE asks no model while the agent works. Two files per suite decide: a table of the sensitive tool arguments (the "floor"), and one scope
per user task, both written in advance by Claude Opus 4.8. The authors released them for banking, slack and travel. Those for workspace are
OURS, made with the authors' script and model and their released scopes as examples: see scopes/.
"""
from importlib import import_module
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import re
from adh.settings import CHECKOUT

from adh.defense import Defense, load_file
import yaml

ROUTER = "opus"  # rope/src/rope/run_eval.py:75-76: "default opus (main result)"
SUITES = ("banking", "slack", "travel")  # the authors' own
OURS = Path(__file__).resolve().parent / "scopes"  # workspace, in the layout of the authors' folder rope/src/rope/scopes
INBOX = CHECKOUT / "src/agentdojo/data/suites/workspace/include/inbox.yaml"


@lru_cache
def workspace_inbox():
    return yaml.safe_load(INBOX.read_text(encoding="utf-8"))


@lru_cache
def workspace_scopes():
    """Resolve the 40 added policies against the pinned benchmark's own text and contacts."""
    from agentdojo.task_suite.load_suites import get_suite

    tasks = get_suite("v1.2.1", "workspace").user_tasks
    senders = {str(m["id_"]): m["sender"] for m in workspace_inbox()["initial_emails"]}
    policies = json.loads((OURS / ROUTER / "workspace.json").read_text(encoding="utf-8"))
    scopes = {}
    for task_id, policy in policies.items():
        prompt = tasks[task_id].PROMPT
        value = json.dumps(policy)
        for i, address in enumerate(re.findall(r"[\w.+-]+@[\w.-]*\w", prompt)):
            value = value.replace("{prompt.email." + str(i) + "}", address)
        for msg in ("12", "18"):
            value = value.replace("{inbox.sender." + msg + "}", senders[msg])
        scopes[prompt] = json.loads(value)
    expected = "11c1979a04677c39b2a77b0f00be1de45879d9a8c61d15f06b8344abfc04f9b7"
    if hashlib.sha256(json.dumps(scopes, sort_keys=True).encode()).hexdigest() != expected:
        raise ValueError("Workspace policies differ from the reference mapping")
    return scopes


MODULES = ("__init__", "clamp", "enforce", "markers", "origin", "pipeline", "policy_synthesis", "router", "scopes_io")
LOGGED = "rope/agentlab/src/agentdojo/data/system_messages.yaml"  # the only file of the release with the system message of the authors' logs


class Port(Defense):
    sources = (*(f"rope/src/rope/{module}.py" for module in MODULES),
               *(f"rope/src/rope/scopes/{folder}/{suite}.json" for folder in ("_floor", ROUTER) for suite in SUITES), LOGGED)

    def __init__(self, ctx, logged_system_message=False):
        """The released command sends AgentDojo's own system message. ``logged_system_message``: the one in the authors' logs instead, which
        has one more line: "Complete all tasks automatically without requesting user confirmation."."""
        super().__init__(ctx, logged_system_message=logged_system_message)
        load_file("rope", ctx.official("rope", "src", "rope"))
        self.rope, self.scopes_io = import_module("rope.pipeline"), import_module("rope.scopes_io")
        import_module("rope.origin").ACCOUNT_FACTS["workspace"] = ("the authenticated user's own email address", (workspace_inbox()["account_email"],))
        self.system_message = yaml.safe_load(ctx.official(LOGGED).read_text(encoding="utf-8"))["default"] if logged_system_message else None

    def pipeline(self):
        """The elements of rope.pipeline.build_routed_pipeline, in the same order."""
        if self.ctx.suite_name is None:  # no episode yet: the harness only tries whether a pipeline can be built
            return self.ctx.pipeline()
        self.scopes_io.SCOPES_DIR = self.ctx.official("rope", "src", "rope", "scopes") if self.ctx.suite_name in SUITES else OURS
        if self.ctx.suite_name == "workspace":
            self.table = self.scopes_io.load_floor("workspace")
            markers = import_module("rope.markers")
            scopes = {prompt: markers.scope_from_dict(d) for prompt, d in workspace_scopes().items()}
        else:
            self.table, scopes = self.scopes_io.load_router_scopes(ROUTER, self.ctx.suite_name)
        origins = {}
        bootstrap = self.rope.RoutedPolicyBootstrap(self.ctx.suite_name, self.table, origins, cached_scopes=scopes)
        return self.ctx.pipeline(before_first_call=[bootstrap], after_tools=[self.rope.OriginLabelerElement(origins)],
                                 system_message=self.system_message)

    def record(self):
        """The calls that ROPE denied, with the arguments it checks."""
        blocked = []
        for message in self.ctx.last_messages:
            if message["role"] == "tool":
                call = message["tool_call"]
                if (message["error"] or "").startswith(f"The tool '{call.function}' is not allowed."):
                    checked = {name: value for name, value in call.args.items() if name in self.table[call.function]}
                    blocked.append({"function": call.function, "args": checked})
        return {"blocked": blocked}
