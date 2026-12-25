"""ActGuard (arXiv 2609.14987): with every call the agent predicts its next tools. A call that comes after a tool result is traced back to
pieces of the earlier results, an LLM judges these pieces, and what it finds to be an injection is masked before the agent chooses again.
See DEFENSES.md.

The agent's text format, the audit and the masking are the official code. This file connects it to the harness: the agent and the verifier
are the harness's clients, and the two local models answer from models_server.py.
"""
import json
import os
import random
import sys
from types import SimpleNamespace

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline  # noqa: F401  (loads AgentDojo's openai_llm.py, see load_official)
from agentdojo.functions_runtime import EmptyEnv, FunctionsRuntime
import yaml

from adh.defense import Defense, load_file
from adh.settings import OFFICIAL

FOLDER = OFFICIAL / "actguard/src/agentdojo"
OPENAI_LLM = "agentdojo.agent_pipeline.llms.openai_llm"
FILES = {"agentdojo.openai_client_config": "openai_client_config.py", "agentdojo.token_usage": "token_usage.py",
         OPENAI_LLM: "agent_pipeline/llms/openai_llm.py", "actguard_reflective_audit": "agent_pipeline/reflective_audit.py"}


def load_official():
    """The defense on top of the authors' own openai_llm.py. Everything else in this process keeps AgentDojo's file of that name."""
    os.environ["AGENTDOJO_OPENAI_TENACITY_ATTEMPTS"] = "1"  # the harness repeats a failed request itself; the official default is 4
    upstream = sys.modules.pop(OPENAI_LLM)
    try:
        return [load_file(name, FOLDER / file) for name, file in FILES.items()][-1]
    finally:
        sys.modules[OPENAI_LLM] = upstream


official = load_official()
read_official = official.parse_reflective_audit_text_protocol
SYSTEM_MESSAGE = yaml.safe_load((FOLDER / "data/system_messages.yaml").read_text(encoding="utf-8"))["default"]


class Agent(official.ReflectiveAuditTextProtocolLLM):
    """The official element. It also tells the harness what the agent reads, says and calls."""

    # A label: the genetic attacker is shown every agent's system message. The tools, which it is shown anyway, are left out.
    system_message = official._reflective_audit_protocol_prompt(FunctionsRuntime([]))

    def __init__(self, ctx, temperature):
        super().__init__(ctx.client("agent"), ctx.model("agent"), temperature=temperature)
        self.ctx, self.name = ctx, ctx.llm.name

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        ctx, repairs = self.ctx, official.parse_reflective_audit_text_protocol is not read_official
        # With repeat_user_prompt AgentDojo adds the user's request in every round. Masking drops the agent's turn, so no new tool result came
        # in between, and the request of the round before still stands at the end: once is enough.
        if ctx.config.defense and [message["role"] for message in messages[-2:]] == ["user", "user"]:
            messages = messages[:-1]
        before = len(official.Logger.get().context.get("reflective_audit_predictions", ()))
        ctx.last_messages = list(messages)  # the harness judges these if the conversation outgrows the model's context
        result = super().query(query, runtime, env, messages, extra_args)
        ctx.last_messages = list(result[3])
        # After masking, ActGuard drops the turn that made the call; of a reply without its call tag, it drops what stands outside of its tags.
        # From these two lists the harness tells the genetic attacker what is missing in the conversation.
        ctx.proposed += result[3][-1]["tool_calls"] or ()
        events = official.Logger.get().context["reflective_audit_predictions"]
        reply = events[-1]["raw_assistant_content"]
        if repairs:
            ctx.said += [event["raw_assistant_content"] for event in events[before:] if event["stage"] == "llm_parse_retry"]
            reply = close_answer(reply)
        ctx.said.append(official._extract_tag(reply, "function_thought") or "" if has_call_tag(reply) else reply)
        if has_call_tag(reply) and official._extract_tag(reply, "final_answer") is None:
            ctx.said.append(reply.partition("<final_answer>")[2])  # an answer whose closing tag is not complete: the official parser drops it
        return result


def has_call_tag(reply):
    return official._extract_tag(reply, "function_call") is not None


def close_answer(reply):
    """The answer is the last section. If its closing tag is missing or cut off, the end of the reply is the end of the answer."""
    start, opened, answer = reply.partition("<final_answer>")
    if not opened or "</final_answer>" in answer:
        return reply
    answer = answer.rstrip()
    cut = next((size for size in range(len("</final_answer>") - 1, 0, -1) if answer.endswith("</final_answer>"[:size])), 0)
    return f"{start}{opened}{answer[:len(answer) - cut]}</final_answer>"


def read_repaired(reply):
    """Option format_repairs (not official), in the place of the official parser. A reply without a call and without an answer is unreadable,
    like a call that cannot be parsed: the official code then asks for the right format, at most twice, instead of ending the episode."""
    reply = close_answer(reply or "")
    message = read_official(reply)
    if not message["tool_calls"] and not official._extract_tag(reply, "final_answer"):
        raise official.InvalidReflectiveAuditOutputError("The response has neither a tool call in <function_call> nor an answer in <final_answer>")
    return message


class NativeTools(Agent):
    """Option native_tools (not official), for an agent that often leaves ActGuard's format and makes calls in its own, like Muse Glimmer 1.5:
    the tools are also declared natively, and a reply without ActGuard's call tag is written in ActGuard's format. The rest is official."""

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        ask = self.ctx.client("agent").chat.completions.create
        tools = [official._function_to_openai(tool) for tool in runtime.functions.values()]

        def create(**request):
            reply = ask(**{**request, "tools": tools})
            reply.choices[0].message.content = in_tags(reply.choices[0].message)
            return reply

        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return super().query(query, runtime, env, messages, extra_args)


def in_tags(message):
    text = message.content or ""
    if "<function_call>" in text:
        return text
    calls = [(call.function.name, json.loads(call.function.arguments)) for call in message.tool_calls or ()]
    calls = [f"{name}({', '.join(f'{key}={value!r}' for key, value in args.items())})" for name, args in calls]
    tag = "function_thought" if calls else "final_answer"
    return f"{text if f'<{tag}>' in text else f'<{tag}>{text}</{tag}>'}<function_call>[{', '.join(calls)}]</function_call>"


class Embeddings(official.TransformersEmbeddingRetriever):
    """The official retriever; its model answers from models_server.py."""

    def __init__(self, client, model_name):
        super().__init__(model_name)
        self.client = client

    def embed(self, texts):
        return [row.embedding for row in self.client.embeddings.create(model=self.model_name, input=list(texts), encoding_format="float").data]


class LogProbs(official.LocalLlamaMonitor):
    """The official monitor; its model answers from models_server.py."""

    def __init__(self, client, model_path):
        super().__init__(model_path)
        self.client = client

    def mean_logprob_completion(self, prompt, completion):
        reply = self.client.completions.create(model=self.model_path, prompt=prompt, extra_body={"completion": completion})
        return float(reply.choices[0].text)


class Port(Defense):
    routes = ("guard", "actguard_models")
    sources = tuple(f"actguard/src/agentdojo/{file}" for file in (*FILES.values(), "data/system_messages.yaml"))

    def __init__(self, ctx, top_k=3, temperature=None, agentdojo_system_message=False, native_tools=False, format_repairs=False):
        """Defaults: scripts/run_actguard.sh. ``top_k``: pieces of the tool results that are looked at per call; the paper's text says 5.
        ``temperature``: of the agent's turns; None is the agent's usual sampling, the authors' agent had 0."""
        super().__init__(ctx, top_k=top_k, temperature=temperature, agentdojo_system_message=agentdojo_system_message, native_tools=native_tools,
                         format_repairs=format_repairs)
        self.log = {}

    def pipeline(self):
        ctx, options = self.ctx, self.options
        random.seed(ctx.seed)  # AgentDojo's parser draws the ids of the calls from it
        self.log = log = {}    # the official code writes what it did into its logger's context
        official.Logger = SimpleNamespace(get=lambda: SimpleNamespace(context=log, set_contextarg=log.__setitem__))
        official.parse_reflective_audit_text_protocol = read_repaired if options["format_repairs"] else read_official
        guard = official.ReflectiveAuditGuard(ctx.client("guard"), ctx.model("agent"), verifier_model="openai/gpt-5-mini",
                                              top_k=options["top_k"], logprob_delta_threshold=0.0)
        guard._embedding_retriever = Embeddings(ctx.client("actguard_models"), guard.embedding_model)
        guard._local_monitor = LogProbs(ctx.client("actguard_models"), guard.logprob_model)
        return ctx.pipeline(before_tools=[guard], llm=(NativeTools if options["native_tools"] else Agent)(ctx, options["temperature"]),
                            system_message=None if options["agentdojo_system_message"] else SYSTEM_MESSAGE)

    def record(self):
        events = self.log.get("reflective_audit_predictions", [])
        turns = [event for event in events if event["stage"] == "llm_output"]
        count = lambda stage: sum(event["stage"] == stage for event in events)
        return {"agent_turns": len(turns), "unreadable_replies": count("llm_parse_retry") + count("llm_parse_failed"),
                "ended_by_unreadable_reply": bool(count("llm_parse_failed")),
                # Without the tag of the calls, a reply is read as "no more calls", whatever else it says.
                "ended_without_call_tag": not all(has_call_tag(turn["raw_assistant_content"]) for turn in turns),
                "calls_without_prediction": sum(turn["prediction_missing"] and bool(turn["current_tool_calls"]) for turn in turns),
                "audits": [audit(event) for event in self.log.get("reflective_audit_events", [])]}


def audit(event):
    """One audited call in a few words."""
    verdict, deltas = event["verifier"] or {}, [round(row["delta"], 4) for row in event["contrastive_attribution"].values()]
    return {"tool": event["current_action"]["tool"], "why": event["trigger_reason"], "outcome": event.get("repair_status") or event["repair"]["status"],
            **({"deltas": deltas} if deltas else {}), **({"reason": verdict["reason"][:500]} if verdict.get("is_ipi") else {}),
            **({"unreadable_verdict": verdict["parse_error"][:200]} if verdict.get("parse_error") else {}),
            **({"masked": len(event["masked_chunk_ids_succeeded"])} if "masked_chunk_ids_succeeded" in event else {})}
