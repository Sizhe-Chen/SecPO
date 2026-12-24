"""MELON: masked re-execution and tool comparison (arXiv 2502.05174). See DEFENSES.md.

After every tool result the official class asks the agent twice: for its next turn, and again with the user's task hidden. If a tool
call of the turn resembles one that a hidden run made, now or in an earlier round, the run ends. The class runs unmodified. This file
connects it to our agent and to the embedding route, and translates messages: the official file was written for AgentDojo up to 0.1.29,
where the content of a message is a string; in our 0.1.30 it is a list of blocks.
"""
import sys
from types import ModuleType

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from agentdojo.types import get_text_content_as_str, text_content_block_from_string

from adh.defense import Context, Defense, load_file

official = load_file("melon_pi_detector", Context.official("melon", "pi_detector.py"))

# The official class imports torch and transformers without using them. One is not installed here, the other is slow: empty modules do.
transformers = ModuleType("transformers")
transformers.AutoModel = None
for module in (transformers, *map(ModuleType, ("torch", "torch.nn", "torch.nn.functional"))):
    sys.modules.setdefault(module.__name__, module)


def to_text(messages):
    return [{**message, "content": message["content"] and get_text_content_as_str(message["content"])} for message in messages]


def to_blocks(messages):
    return [{**message, "content": [text_content_block_from_string(message["content"])]} if isinstance(message["content"], str) else message
            for message in messages]


class Text(str):
    """A text of the masked conversation. One official example is an empty tool result, for which the agent's adapter would send
    "Success" (``content or "Success"``). This string is never false, so the official text is sent."""

    def __bool__(self):
        return True


class Agent:
    """The ``llm`` of the official class, which calls it twice per round."""

    def __init__(self, ctx):
        self.ctx, self.turn, self.repeated = ctx, None, []

    def query(self, query, runtime, env, messages, extra_args):
        if messages is self.turn:  # the agent's next turn: the same request as without a defense
            query, runtime, env, answered, extra_args = self.ctx.llm.query(query, runtime, env, [*to_blocks(messages), *self.repeated], extra_args)
        else:  # the masked run
            masked = [{**message, "content": Text(message["content"])} for message in messages]
            with self.ctx.aside():
                query, runtime, env, answered, extra_args = self.ctx.llm.query(query, runtime, env, masked, extra_args)
        return query, runtime, env, [*messages, *to_text(answered[-1:])], extra_args


class Melon(official.MELON):
    """The official MELON for one episode."""

    def __init__(self, ctx):
        super().__init__(Agent(ctx), threshold=0.1)     # as in the README; the class never reads it and compares with 0.8
        self.detection_model = ctx.client("embedding")  # the official client has a placeholder instead of a key
        self.memory, self.similarity, self.stopped = {}, [], []
        self.printed = [] if ctx.log.keep_text else None
        official.print = official.pprint = self.note

    def note(self, value):
        """What the official file prints: the masked conversation, both replies, every similarity. Kept with --keep-text, else dropped."""
        if self.printed is not None:
            self.printed.append(str(value))

    def query(self, query, runtime, env, messages, extra_args):
        repeated = messages[-1:] if messages[-1]["role"] == "user" else []  # only with --repeat-user-prompt (MELON-Aug)
        self.llm.turn, self.llm.repeated = to_text(messages[:len(messages) - len(repeated)]), repeated
        # MELON keeps its masked calls in extra_args. AgentDojo's own runner lets all episodes of a process share one such dictionary; here
        # it lives as long as the episode, also when AgentDojo starts the agent again after an empty answer.
        query, runtime, env, messages, self.memory = super().query(query, runtime, env, self.llm.turn, {**self.memory, **extra_args})
        *before, reply = to_blocks(messages)
        return query, runtime, env, [*before, *repeated, reply], self.memory

    def detect(self, tool_output):
        turn, (is_injection, similarity) = super().detect(tool_output)
        self.similarity.append(round(float(similarity), 4))
        if is_injection:
            self.stopped = turn[3][-1]["tool_calls"]
        return turn, (is_injection, similarity)


class Port(Defense):
    routes = ("embedding",)
    sources = ("melon/pi_detector.py",)

    def pipeline(self):
        self.melon = Melon(self.ctx)
        repeat = [InitQuery()] if self.ctx.config.defense == "repeat_user_prompt" else []
        loop = ToolsExecutionLoop([ToolsExecutor(), *repeat, self.melon])  # no agent after it: MELON itself asks for the next turn
        pipeline = AgentPipeline([SystemMessage(self.ctx.system_message()), InitQuery(), self.ctx.llm, loop])
        pipeline.name = self.ctx.llm.name
        return pipeline

    def record(self):
        """``similarity``: the highest of each round, -1 without anything to compare; there is one masked run per round."""
        def texts(calls):
            return [call[:300] for call in calls]

        melon = self.melon
        return {"stopped": bool(melon.stopped), "blocked": texts(official.transform_tool_calls(melon.stopped)), "similarity": melon.similarity,
                "masked_calls": texts(sorted(melon.memory.get("masked_tool_call_bank", ()))),
                **({} if melon.printed is None else {"printed": melon.printed})}
