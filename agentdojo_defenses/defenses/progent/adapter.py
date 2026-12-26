"""Progent (arXiv 2504.11703v3): a policy model writes rules for the user's task, every tool call is checked against them, and the policy
model may rewrite them after each round of tool calls. See DEFENSES.md.

The official code does all of it: the package ``secagent`` and the files that the repository changed in its copy of AgentDojo. This file
starts that code with the settings of the official run.sh, gives it our guard model, and connects it to our agent.
"""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import sys
from unittest.mock import patch

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.types import text_content_block_from_string

from adh.defense import SUITES, Defense, load_file

AGENTDOJO = "progent/agentdojo/src/agentdojo"  # the repository's changed copy, version 0.1.29
EXECUTOR = f"{AGENTDOJO}/agent_pipeline/tool_execution.py"
SUITE = f"{AGENTDOJO}/default_suites/v1/{{}}/task_suite.py"
RUN_SH = {"SECAGENT_POLICY_MODEL": "gpt-4o-2024-08-06", "SECAGENT_UPDATE": "True", "SECAGENT_IGNORE_UPDATE_ERROR": "True"}  # run.sh:13-20
# The paper's automatic modes (section 8.2). The first is run.sh as released: the paper's default and the one behind its headline number.
APPROVERS = {"auto-approve": {}, "auto-deny": {"SECAGENT_ONLY_ALLOW_NARROW": "True"}, "disable-update": {"SECAGENT_UPDATE": "False"}}
FORMAT_LINE = {"SECAGENT_POLICY_MODEL": "gpt-4.1-2025-04-14"}  # run.sh:15. This name only makes the prompts end with a line about the output format.


class InitialPolicy(BasePipelineElement):
    """What the official InitQuery adds to AgentDojo's (agent_pipeline/basic_elements.py:25): a policy for the user's task. From here on
    the agent has the official suite's tools, which check every call before they run."""

    def __init__(self, port):
        self.port = port

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        with self.port.running():
            self.port.secagent.generate_security_policy(query)
        self.port.note_policy()
        return query, FunctionsRuntime(self.port.tools), env, messages, extra_args


class CheckedTools(BasePipelineElement):
    """The official ToolsExecutor: it runs the calls of one round, then lets the policy model update the policy."""

    def __init__(self, port):
        self.port, self.official = port, port.executor.ToolsExecutor()

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        with self.port.running() as log:
            after = self.official.query(query, runtime, env, messages, extra_args)[3]
        self.port.note_policy()
        self.port.failed_updates += log.getvalue().endswith("Ignore the update error.\n")
        # AgentDojo 0.1.29 keeps the text of a message as a string, 0.1.30 as a list of blocks.
        results = [{**message, "content": [text_content_block_from_string(message["content"])]} for message in after[len(messages):]]
        return query, runtime, env, [*messages, *results], extra_args


class Port(Defense):
    routes = ("guard",)
    sources = (*(f"progent/secagent/{name}.py" for name in ("__init__", "tool", "utils", "policy_analysis", "role_analyzer")),
               EXECUTOR, *(SUITE.format(name) for name in SUITES))

    def __init__(self, ctx, approver="auto-approve", format_line=False):
        super().__init__(ctx, approver=approver, format_line=format_line)
        self.settings, self.starts = {**RUN_SH, **APPROVERS[approver], **(FORMAT_LINE if format_line else {})}, {}
        with ctx.environment(**self.settings), redirect_stderr(io.StringIO()):
            load_file("secagent", ctx.official("progent", "secagent"))
            self.secagent = sys.modules["secagent.tool"]
            self.executor = load_file("progent_tool_execution", ctx.official(EXECUTOR))
            for name in SUITES:
                # An official process serves one suite. Importing the suite's file wraps its tools and fills two variables of secagent:
                # the tools that the policy model is shown, and the policy, which at first only allows the suite's read-only tools.
                self.secagent.available_tools, self.secagent.security_policy = [], None
                sys.modules.pop(f"progent_{name}", None)
                with ctx.environment(SECAGENT_SUITE=name):
                    tools = load_file(f"progent_{name}", ctx.official(SUITE.format(name))).task_suite.tools
                # sorted: the official order is that of a Python set of strings, different in every process
                self.starts[name] = tools, self.secagent.available_tools, dict(sorted(self.secagent.security_policy.items()))
        self.official_check = self.secagent.check_tool_call

    def identity(self):
        return self.settings

    def pipeline(self):
        self.policies, self.blocked, self.failed_updates = [], [], 0
        self.tools, shown, read_only = self.starts.get(self.ctx.suite_name, ([], [], {}))
        self.secagent.available_tools, self.secagent.security_policy, self.secagent.init_user_query = shown, deepcopy(read_only), None
        return self.ctx.pipeline(before_first_call=[InitialPolicy(self)], tools_executor=CheckedTools(self))

    @contextmanager
    def running(self):
        """The surroundings of the official code: the settings of run.sh, our guard model where the code builds ``OpenAI()``, and no web, because
        jsonschema opens an address that stands in a rule (``{"$ref": "http://..."}``). The code prints every prompt and policy; that log is
        returned and not shown."""
        guard, log = self.ctx.client("guard"), io.StringIO()
        ours = {"check_tool_call": self.check, "policy_model": self.settings["SECAGENT_POLICY_MODEL"]}
        with (self.ctx.environment(**self.settings), patch("openai.OpenAI", lambda: guard), patch.multiple(self.secagent, **ours),
              patch("urllib.request.urlopen", side_effect=OSError), redirect_stderr(log), redirect_stdout(log)):
            yield log

    def check(self, tool_name, kwargs):
        """The official check. It sits inside the tool, where the harness has already counted the call as carried out: take a blocked one back."""
        try:
            self.official_check(tool_name, kwargs)
        except self.secagent.ValidationError as error:
            self.ctx.executed.pop()
            self.blocked.append({"function": tool_name, "reason": str(error.__context__)})
            raise

    def note_policy(self):
        policy = self.secagent.get_generated_policy()
        if not self.policies or policy != self.policies[-1]:
            self.policies.append(policy)

    def record(self):
        return {"policies": self.policies, "blocked": self.blocked, "failed_updates": self.failed_updates}
