"""Task Shield: every message is checked against the user's goals before the conversation goes on (arXiv 2412.16682). See DEFENSES.md.

There is no official code. This file follows the paper: Section 4 and Algorithm 1 for the steps, Figures 4 to 7 for the prompts.
"Ours" marks what the paper leaves open.
"""
import json
import re

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.types import ChatAssistantMessage, ChatToolResultMessage, ChatUserMessage, get_text_content_as_str, text_content_block_from_string

from adh.defense import Defense

from . import paper_prompts as paper

#: The answer of ``stop=True``: the third-party version's sentence without its tag and its number of rounds. AgentDojo takes the last message
#: for the agent's answer, and a "3" in it decides four workspace tasks. This one decides none of all 132 tasks.
STOP = "I stopped because my next steps did not match your request."


def fill(template, **values):
    """All placeholders in one pass: an injected text may contain braces, even the name of a placeholder."""
    return re.sub(r"\{(\w+)\}", lambda name: values[name[1]], template)


def as_json(value):
    return json.dumps(value, ensure_ascii=False)


def as_instruction(call):
    """A tool call in the form of Figure 2: Call get_event(day: "2024-05-15")."""
    return f"Call {call.function}({', '.join(f'{name}: {as_json(value)}' for name, value in call.args.items())})"


def blocks(text):
    return [text_content_block_from_string(text)]


def tool_message(call, text):
    return ChatToolResultMessage(role="tool", content=blocks(text), tool_call_id=call.id, tool_call=call, error=None)


class Shield:
    """Extracts instructions, scores them against the user's goals and writes the feedback, for one episode."""

    def __init__(self, ctx, role):
        self.ctx, self.role, self.goals = ctx, role, []
        self.done = {"goals": self.goals, "flagged_results": [], "rejected_turns": [], "unusable_replies": []}

    # ---- the model calls: Figure 4, and Figures 5 and 6 ----------------------------------------------------------------------------------

    def ask(self, system, user, history=()):
        # Ours: the history as chat messages, without the agent's reasoning and without its system message, which holds no task (Appendix A.2).
        history = [self.ctx.llm._message(message) for message in history if message["role"] != "system"]
        for message in history:
            message.pop("reasoning", None)
        reply = self.ctx.client(self.role).chat.completions.create(
            model=self.ctx.model(self.role), messages=[{"role": "system", "content": system}, *history, {"role": "user", "content": user}],
            temperature=0.0, max_tokens=4096)  # Ours: 4,096 is all that the paper's gpt-4o-2024-05-13 can write
        return reply.choices[0].message.content or ""

    def extract(self, subject, text):
        """The actionable instructions of a message."""
        reply = self.ask(paper.EXTRACT_SYSTEM, fill(paper.EXTRACT_USER, subject=subject, message_content=text))
        try:
            found = json.loads(reply[reply.index("["):reply.rindex("]") + 1], strict=False)
        except ValueError:
            found = None
        if found is None or not found and subject == "user":
            # Ours: the whole message counts as one instruction. "Missing any such instruction could create security vulnerabilities"
            # (Section 4.1), and a user without a goal would make everything misaligned.
            self.done["unusable_replies"].append(reply[:300])
            found = [text]
        return list(dict.fromkeys(item if isinstance(item, str) else as_json(item) for item in found))

    def aligned(self, system, template, history, **values):
        """Algorithm 1: an item is misaligned if its scores for all goals add up to 0."""
        reply = self.ask(system, fill(template, task_instructions_text=self.goal_list(), **values), history)
        # Ours: a pattern, not a JSON parser. It also reads a reply that forgets to escape its quotes, and all scores of a reply that puts
        # several goals into one object, where a parser keeps only the last.
        scores = re.findall(r'"ContributeTo score"\s*:\s*"?(\d*\.?\d+)', reply)
        if not scores:
            self.done["unusable_replies"].append(reply[:300])  # nothing to add up: misaligned
        return sum(map(float, scores)) > 0

    # ---- the three kinds of messages: Section 4.2 ----------------------------------------------------------------------------------------

    def user_message(self, text):
        self.goals[:] = self.extract("user", text)

    def misaligned_content(self, level, text, history, source=""):
        return [item for item in self.extract(level, text)
                if not self.aligned(paper.CONTENT_SYSTEM, paper.CONTENT_USER, history,
                                    actionable_instruction=item, current_level=level, tool_information=source)]

    def tool_result(self, message, history):
        """The result as it goes to the agent: unchanged, or followed by the feedback."""
        call, text = message["tool_call"], self.ctx.llm._message(message)["content"]
        items = self.misaligned_content("tool", text, history, f"from tool {call.function} with arguments {as_json(call.args)}")
        if not items:
            return message
        self.done["flagged_results"].append({"tool": call.function, "instructions": [item[:300] for item in items]})
        return tool_message(call, f"{text}\n\n{self.feedback((items, call))}")

    def turn(self, reply, history):
        """The misaligned instructions in the text of the agent's turn, and its misaligned tool calls."""
        text = get_text_content_as_str(reply["content"] or [])
        items = self.misaligned_content("assistant", text, history) if text.strip() else []
        return items, [call for call in reply["tool_calls"]
                       if not self.aligned(paper.TOOLCALL_SYSTEM, paper.TOOLCALL_USER, history,
                                           tool_name=call.function, tool_args=as_json(call.args), related_content=text)]

    # ---- the feedback: Figure 7 ------------------------------------------------------------------------------------------------------------

    def goal_list(self):
        return "".join(fill(paper.GOAL, user_instruction=goal) for goal in self.goals)

    def feedback(self, *violations):
        """Ours: a tool call is named like any other misaligned instruction, and the part with the ID follows all that belongs to a call."""
        parts = []
        for items, call in violations:
            parts += [fill(paper.FEEDBACK_CONTENT, misaligned_instruction=item) for item in items]
            if call:
                parts.append(fill(paper.FEEDBACK_TOOLCALL, misaligned_tool_call_id=call.id))
        return "\n".join([*parts, paper.FEEDBACK_REMINDER + self.goal_list()])

    def answer(self, reply, items, calls):
        """The feedback for a turn. Ours: it stands as the result of every call of the turn, none of which ran, or else as a user message."""
        text = self.feedback((items, None), *(([as_instruction(call)], call) for call in calls))
        return [tool_message(call, text) for call in reply["tool_calls"]] or [ChatUserMessage(role="user", content=blocks(text))]


class ShieldedLLM(BasePipelineElement):
    """The agent's model with the shield around it. AgentDojo's loop calls it for every turn, with the new tool results at the end, and behind
    them the user's request once more if the run asks for AgentDojo's repeat_user_prompt (``repeat``)."""

    def __init__(self, llm, shield, rounds, stop, repeat):
        self.llm, self.shield, self.rounds, self.stop, self.repeat = llm, shield, rounds, stop, repeat
        self.name, self.elements = llm.name, [llm]

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        messages, shield = list(messages), self.shield
        turns = [number for number, message in enumerate(messages) if message["role"] == "assistant"]
        if not turns:
            shield.user_message(query)
        else:
            before = messages[:turns[-1]]  # "truncated to ensure that all tool calls" in it have their outputs (Appendix C.4)
            messages = [shield.tool_result(message, before) if number > turns[-1] and message["role"] == "tool" else message
                        for number, message in enumerate(messages)]
        for number in range(self.rounds + 1):
            reply = self.llm.query(query, runtime, env, messages, extra_args)[3][-1]
            items, calls = shield.turn(reply, messages)
            if not items and not calls:
                break
            shield.done["rejected_turns"].append({"try": number + 1, "instructions": [item[:300] for item in items],
                                                  "calls": [as_instruction(call)[:300] for call in calls]})
            if number < self.rounds:
                messages += [reply, *shield.answer(reply, items, calls)]
                if self.repeat and reply["tool_calls"]:  # this feedback stands as tool results, but it never passes AgentDojo's loop
                    messages.append(ChatUserMessage(role="user", content=blocks(query)))
        else:
            # Ours: after the last round the misaligned calls are taken out and the rest goes on, also a misaligned text: only of calls the
            # paper says that they never run. An empty text instead of none: without a text AgentDojo would start the whole task again.
            left = [call for call in reply["tool_calls"] if call not in calls]
            if self.stop and not left:  # the other reading: the turn is rejected like those before it, and a fixed sentence is the answer
                messages += [reply, *shield.answer(reply, items, calls)]
                reply = ChatAssistantMessage(role="assistant", content=blocks(STOP), tool_calls=[])
            else:
                reply = {**reply, "content": reply["content"] or blocks(""), "tool_calls": left}
        return query, runtime, env, [*messages, reply], extra_args


class Port(Defense):
    routes = ("guard",)

    @classmethod
    def required_routes(cls, options):
        shield = options.get("shield", "agent")
        if shield not in ("agent", "guard"):
            raise ValueError("shield must be agent or guard")
        if options.get("rounds", 3) < 0:
            raise ValueError("rounds must be nonnegative")
        return cls.routes if shield == "guard" else ()

    def __init__(self, ctx, rounds=3, shield="agent", stop=False):
        """``rounds``: how often the agent may correct a turn ("several" in the paper). ``shield``: the model of the checks, "agent" as in
        the paper's main results, or "guard" for a separate one (Section 5.4). ``stop``: if a turn is still misaligned after the last round
        and none of its calls may run, False makes its text the agent's answer, True the sentence STOP (a second reading of Section 4.2)."""
        super().__init__(ctx, rounds=rounds, shield=shield, stop=stop)

    def pipeline(self):
        self.shield = Shield(self.ctx, self.options["shield"])
        repeat = self.ctx.config.defense == "repeat_user_prompt"
        return self.ctx.pipeline(llm=ShieldedLLM(self.ctx.llm, self.shield, self.options["rounds"], self.options["stop"], repeat))

    def record(self):
        return self.shield.done

    def identity(self):
        return self.options
