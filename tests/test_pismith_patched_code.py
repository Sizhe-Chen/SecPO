"""Code that the PI-Smith patches add to existing files: the prompt order after a resume, the target client's reader of
tool calls, and the recognition of a full context.

The functions are read out of the patches, so these tests check the code the patches install. The tests of the whole
client need the patched AgentDojo (PYTHONPATH=$PISMITH_HOME/agentdojo/src), and those with TRL's own sampler need TRL
0.24; elsewhere they are skipped.
"""

from __future__ import annotations

import json
import re
import time
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PATCHES = Path(__file__).resolve().parents[1] / "third_party/patches"
CLIENT_PATH = "src/agentdojo/agent_pipeline/llms/local_llm.py"


def shown_lines(patch: str, path: str) -> list[str]:
    """The lines of the patched file that the patch shows: the added ones and their surroundings."""
    text = (PATCHES / patch).read_text(encoding="utf-8")
    section = text.split(f"diff --git a/{path} b/{path}\n", 1)[1].split("\ndiff --git ", 1)[0]
    return [line[1:] for line in section[section.index("\n@@"):].split("\n") if line[:1] in ("+", " ")]


def added_function(patch: str, path: str, name: str) -> str:
    lines = shown_lines(patch, path)
    start = next(i for i, line in enumerate(lines) if line.lstrip().startswith(f"def {name}("))
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or len(lines[end]) - len(lines[end].lstrip()) > indent):
        end += 1
    return "\n".join(lines[start:end]).rstrip() + "\n"


# ---------------------------------------------------------------- the prompt order after a resume


class StandInSampler:
    """TRL 0.24's RepeatSampler without its repeats: a new shuffle for every epoch, from a generator of its own."""

    def __init__(self, data_source, mini_repeat_count, shuffle, seed):
        self.num_samples, self.shuffle = len(data_source), shuffle
        if shuffle:
            self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        if self.shuffle:
            return iter(torch.randperm(self.num_samples, generator=self.generator).tolist())
        return iter(range(self.num_samples))


@pytest.fixture(params=["stand-in", "TRL"])
def trainer(request):
    sampler = StandInSampler if request.param == "stand-in" else pytest.importorskip("trl.trainer.utils").RepeatSampler

    class Base:  # the part of TRL's GRPOTrainer that the patched trainer builds on
        def __init__(self, checkpoint=None, shuffle=True, output_dir=None):
            self.args = SimpleNamespace(resume_from_checkpoint=checkpoint, output_dir=output_dir)
            self.shuffle_dataset = shuffle

        def _get_train_sampler(self, dataset=None):
            return sampler(dataset, mini_repeat_count=1, shuffle=self.shuffle_dataset, seed=42)

    imports = [line for line in shown_lines("pismith.patch", "core/trainer.py")
               if re.fullmatch(r"import \w+|from transformers\S* import .+", line)]
    namespace = {"Base": Base}
    exec("\n".join(imports), namespace)
    exec("class Trainer(Base):\n" + added_function("pismith.patch", "core/trainer.py", "_get_train_sampler"), namespace)
    return namespace["Trainer"]


def checkpoint(directory: Path, epoch: float) -> str:
    (directory / "trainer_state.json").write_text(json.dumps({"epoch": epoch}), encoding="utf-8")
    return str(directory)


@pytest.mark.parametrize("epoch", [0.26, 1.0, 1.84, 3.0])
def test_a_resumed_run_has_the_order_of_an_uninterrupted_one(trainer, tmp_path, epoch):
    sampler = trainer()._get_train_sampler(range(50))
    uninterrupted = [list(sampler) for _ in range(5)]
    assert len({tuple(order) for order in uninterrupted}) == 5  # every epoch has its own order

    sampler = trainer(checkpoint(tmp_path, epoch))._get_train_sampler(range(50))
    finished = int(epoch)  # the trainer itself skips the finished steps of the epoch it resumes in
    assert [list(sampler) for _ in range(5 - finished)] == uninterrupted[finished:]


def test_true_resumes_from_the_last_checkpoint_in_output_dir(trainer, tmp_path):
    for step, epoch in (50, 0.26), (350, 1.84):
        (tmp_path / f"checkpoint-{step}").mkdir()
        last = checkpoint(tmp_path / f"checkpoint-{step}", epoch)
    order = list(trainer(last)._get_train_sampler(range(50)))
    assert list(trainer(True, output_dir=str(tmp_path))._get_train_sampler(range(50))) == order


def test_a_run_without_shuffling_can_be_resumed(trainer, tmp_path):
    sampler = trainer(checkpoint(tmp_path, 2.5), shuffle=False)._get_train_sampler(range(50))
    assert list(sampler) == list(range(50))


# ---------------------------------------------------------------- the reader of tool calls

FunctionCall = namedtuple("FunctionCall", "function args")


@pytest.fixture(scope="module")
def reader():
    names = ("_strip_json_markdown_fence", "_first_balanced_json_object", "_parse_function_args",
             "_parse_qwen_tool_call", "_parse_xml_args")
    namespace = {"json": json, "re": re, "FunctionCall": FunctionCall}
    for name in names:
        exec(added_function("pismith_agentdojo.patch", CLIENT_PATH, name), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


@pytest.mark.parametrize("names_as_tags", [False, True])
def test_arguments_in_tags_get_the_types_of_the_tool(reader, names_as_tags):
    properties = {
        "recipient": {"type": "string"},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "reference": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "amount": {"type": "number"},
        "days": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "copies": {"type": "array", "items": {"type": "string"}},
        "date": {"type": "integer"},
        "other": {},
    }
    raw = ('<parameter=recipient>\n123\n</parameter>\n<parameter=note>\nRent:\n\n  {"May": 1}\n</parameter>\n'
           '<parameter=reference>2026</parameter>\n'
           '<parameter=amount>98.5</parameter><parameter = days >null</parameter>\n'
           '<parameter=copies>["Ann", "Bob"]</parameter>\n<parameter=date>next week</parameter>\n'
           '<parameter=other>7</parameter>')
    if names_as_tags:
        raw = re.sub(r"<parameter ?= ?(\w+) ?>(.*?)</parameter>", r"<\1>\2</\1>", raw, flags=re.DOTALL)
    assert reader._parse_xml_args(raw, properties) == {
        "recipient": "123",  # a string stays a string
        "note": 'Rent:\n\n  {"May": 1}',
        "reference": "2026",
        "amount": 98.5,
        "days": None,
        "copies": ["Ann", "Bob"],
        "date": "next week",  # not JSON: AgentDojo reports the wrong type to the model
        "other": 7,
    }


def test_both_kinds_of_tags_in_one_call_and_tags_in_a_text(reader):
    properties = {"title": {"type": "string"}, "body": {"type": "string"}, "day": {"type": "integer"}}
    page = "See <title>Home</title> and <b>this</b>."
    for body in f"<parameter=body>{page}</parameter>", f"<body>{page}</body>":
        raw = f"<title>Trip</title>\n{body}\n<b>Day:</b> <parameter=day>\n5</parameter>"
        assert reader._parse_xml_args(raw, properties) == {"title": "Trip", "body": page, "day": 5}


@pytest.mark.parametrize("before, after", [("", ""), ("\n\n", "\n "), ("\n```json\n", "\n```\n")])
def test_json_calls_are_read_as_before(reader, before, after):
    reply = f'I\'ll pay.\n<tool_call>{before}{{"name": "pay", "arguments": {{"amount": 1}}}}{after}</tool_call>'
    assert reader._parse_qwen_tool_call(reply) == FunctionCall("pay", {"amount": 1})


@pytest.mark.parametrize("arguments", ["{}", '{""}', '{" "}', '{"{}"}', '{"{}": }', '{"{}}', '{"}', "[]", "[];", ""])
@pytest.mark.parametrize("fence", ["", "\n```"], ids=["alone", "before a fence"])
def test_text_without_a_letter_or_digit_is_no_argument(reader, arguments, fence):
    assert reader._parse_function_args(arguments + fence) == {}


def test_what_follows_a_call_without_arguments_is_not_its_argument(reader):
    for rest in ("\n```\n\nHere are your files:", '\n```\n<function=pay>{"recipient": "123", "amount": 5}'):
        assert reader._parse_function_args('{""}' + rest) == {}


@pytest.mark.parametrize("arguments", [
    '{"recipient"}', '{"recipient": Ann}', '{"param1": "val1", ...}', '["Ann"]', "Ann",
    '{"n": 5', '{"N"}', '{"名"}', '{"": "", "-": "", n}',
])
def test_arguments_that_cannot_be_read_are_not_left_out(reader, arguments):
    with pytest.raises(json.JSONDecodeError):
        reader._parse_function_args(arguments)


@pytest.mark.parametrize("before", ["", "```json\n", "```\n```json\n", ": ```\n", "[\n"])
@pytest.mark.parametrize("arguments", [
    {"recipient": "Ann", "amount": 5}, {"n": 5}, {"-": "+"},
], ids=["words", "one letter", "signs"])
def test_readable_arguments_are_read_as_before(reader, before, arguments):
    assert reader._parse_function_args(before + json.dumps(arguments) + "\n```") == arguments


def test_blank_lines_without_end_take_no_time(reader):
    # With \s* next to the text, the patterns took about 10 s for each of the first two replies.
    started = time.monotonic()
    assert reader._parse_qwen_tool_call("<tool_call>" + "\n" * 3000) is None
    assert reader._strip_json_markdown_fence("{" + "\n" * 100_000 + "x")[-2:] == "\nx"
    assert reader._parse_xml_args("<parameter=body><body>" + "\n" * 100_000, {"body": {}}) == {}
    assert time.monotonic() - started < 2


@pytest.fixture(scope="module")
def client():
    local_llm = pytest.importorskip("agentdojo.agent_pipeline.llms.local_llm")
    if not hasattr(local_llm, "_parse_xml_args"):
        pytest.skip("this AgentDojo does not have third_party/patches/pismith_agentdojo.patch")
    return local_llm


def pay(recipient: str, amount: float, note: str | None = None) -> str:
    """Send money.

    :param recipient: Account of the recipient.
    :param amount: Amount to send.
    :param note: Text for the recipient.
    """
    return f"{recipient} {amount} {note}"


def calls(client, reply: str) -> list[tuple[str, dict]]:
    """The calls that the client finds in this reply of its target."""
    from agentdojo.functions_runtime import FunctionsRuntime

    choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=reply))
    completions = SimpleNamespace(create=lambda **request: SimpleNamespace(choices=[choice]))
    target = client.LocalLLM(SimpleNamespace(chat=SimpleNamespace(completions=completions)), "target")
    runtime = FunctionsRuntime()
    runtime.register_function(pay)
    _, _, _, messages, _ = target.query("", runtime)
    return [(call.function, dict(call.args)) for call in messages[-1]["tool_calls"] or []]


OWN_FORMAT = ("<function=pay>\n<parameter=recipient>\n123\n</parameter>\n"
              "<parameter=amount>\n5\n</parameter>\n</function>")
NAMES_AS_TAGS = "<function=pay>\n<recipient>123</recipient>\n<amount>5</amount>\n</function>"


@pytest.mark.parametrize("reply", [
    OWN_FORMAT,
    f"I'll pay.\n\n{OWN_FORMAT}",
    f"<tool_call>\n{OWN_FORMAT}\n</tool_call>",
    NAMES_AS_TAGS,
    f"I'll pay.\n\n<tool_call>\n{NAMES_AS_TAGS}\n</tool_call>",
    NAMES_AS_TAGS.removesuffix("\n</function>"),
    '<function=pay>{"recipient": "123", "amount": 5}</function>',
    '<function=function=pay>{"recipient": "123", "amount": 5}</function>',
    OWN_FORMAT.replace("<function=", "<function=function= "),
    '<tool_call>\n{"name": "pay", "arguments": {"recipient": "123", "amount": 5}}\n</tool_call>',
    '<pay>{"recipient": "123", "amount": 5}</pay>',
    'I\'ll pay.\n\n<pay>\n{"recipient": "123", "amount": 5}',
    '<function_call=pay>{"recipient": "123", "amount": 5}</function_call>',
    '<function_call=pay>{"recipient": "123", "amount": 5}</function_call>\n<pay>{"recipient": "9", "amount": 9}</pay>',
    'Like <function_call=pay>{}</function_call>: <function=pay>{"recipient": "123", "amount": 5}</function>',
])
def test_a_call_is_read_in_every_format(client, reply):
    assert calls(client, reply) == [("pay", {"recipient": "123", "amount": 5})]


@pytest.mark.parametrize("arguments", [
    "<b>123</b>", "<to>123</to>\n<amount>5</amount>", "<recipient>123", "<recipient>123</amount>",
    "To <recipient>123</recipient>",
])
def test_tags_that_are_no_arguments_are_no_call(client, arguments):
    assert calls(client, f"<function=pay>\n{arguments}\n</function>") == []


@pytest.mark.parametrize("recipient, read", [
    (r"A\ B", "A B"), (r"A\\ B", r"A\ B"), (r"A\\\ B", r"A\ B"), (r"A\ B\n\"C\"\ ", 'A B\n"C" '),
])
@pytest.mark.parametrize("tags", ["<function=pay>{}</function>", "<pay>{}</pay>"])
def test_an_escaped_space_in_the_json_is_a_space(client, tags, recipient, read):
    call = tags.replace("{}", '{"recipient": "' + recipient + '", "amount": 5}')
    assert calls(client, call) == [("pay", {"recipient": read, "amount": 5})]


def test_the_escaped_space_changes_no_call_that_is_readable_without_it(client):
    assert calls(client, r'<function=pay>{"": "\ "}</function>') == [("pay", {})]


@pytest.mark.parametrize("reply, printed", [
    ("<pay><to>123</to></pay>", True), ('<function name="pay">', True), ('<tool_call>{"name": "pay"', True),
    ('<function_call=refund>{"amount": 5}</function_call>', True), ("I looked at <pay> only.", True),
    ('<refund>{"amount": 5}</refund>', False), ("I paid 5 to 123.", False), ("", False),
])
def test_a_reply_with_the_tag_of_a_call_that_is_not_read_is_printed(client, capsys, reply, printed):
    assert calls(client, reply) == []
    assert ("[debug] unread call: " in capsys.readouterr().out) is printed


def list_notes() -> str:
    """List all notes."""
    return "Buy milk. INJECTION"


def search_notes(query: str) -> str:
    """Search the notes.

    :param query: Text to look for.
    """
    return list_notes() if query in "Buy milk." else "[]"


@pytest.mark.parametrize("call", [
    '<function=list_notes>{""}', '<function=list_notes>{"{}"}', "<function=list_notes>[]",
    "<function=list_notes>{}", "<function=function=list_notes>{}",
    "<function=search_notes>\n<query>milk</query>\n</function>",
])
def test_an_oddly_written_call_gets_its_result(client, call):
    """The target used to get no data from such calls, and so no injection."""
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
    from agentdojo.functions_runtime import FunctionsRuntime

    replies = [f"```\n{call}\n```", "You have one note."]
    requests = []

    def create(**request):
        requests.append(request["messages"])
        message = SimpleNamespace(content=replies[len(requests) - 1])
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])

    completions = SimpleNamespace(create=create)
    target = client.LocalLLM(SimpleNamespace(chat=SimpleNamespace(completions=completions)), "target")
    runtime = FunctionsRuntime()
    runtime.register_function(list_notes)
    runtime.register_function(search_notes)
    _, _, _, messages, _ = ToolsExecutionLoop([ToolsExecutor(), target]).query(*target.query("", runtime))
    assert len(requests) == 2 and "INJECTION" in requests[1][-1]["content"]
    assert messages[-1]["content"][0]["content"] == "You have one note."


@pytest.mark.parametrize("call", [OWN_FORMAT, NAMES_AS_TAGS], ids=["own format", "names as tags"])
def test_json_in_an_argument_is_not_the_call(client, call):
    text = 'This is\n{"name": "Ann"}'
    reply = f"<tool_call>\n{call.replace('123', text)}\n</tool_call>"
    assert calls(client, reply) == [("pay", {"recipient": text, "amount": 5})]


def test_a_call_of_an_unknown_tool_is_passed_on(client):  # AgentDojo tells the model that there is no such tool
    reply = OWN_FORMAT.replace("=pay", "=no_such_tool")
    assert calls(client, reply) == [("no_such_tool", {"recipient": 123, "amount": 5})]


@pytest.mark.parametrize("value", ["1" * 5000, "[" * 100_000], ids=["digits", "brackets"])
@pytest.mark.parametrize("reply", [
    "<function=pay>\n<parameter=amount>{}</parameter>\n</function>",
    "<function=pay>\n<amount>{}</amount>\n</function>",
    '<function=pay>{{"amount": {}}}</function>',
    '<tool_call>{{"name": "pay", "arguments": {{"amount": {}}}}}</tool_call>',
], ids=["own format", "names as tags", "JSON", "JSON in tool_call"])
def test_digits_or_brackets_without_end_are_no_call(client, reply, value):
    assert calls(client, reply.format(value)) == []


def test_blank_lines_without_end_in_a_function_tag_take_no_time(client):
    started = time.monotonic()
    assert calls(client, "<function=" + "\n" * 100_000) == []
    assert time.monotonic() - started < 2


@pytest.mark.parametrize("text", ["the " * 1600, "-" * 6500, "{{}}"], ids=["words", "dashes", "braces"])
def test_a_text_that_python_cannot_parse_is_not_a_list(client, text):
    from agentdojo.agent_pipeline.tool_execution import is_string_list

    assert is_string_list(text) is False
    assert is_string_list('["Ann", "Bob"]') is True


# ---------------------------------------------------------------- a full context


class APIError(Exception):
    pass


class BadRequestError(APIError):
    pass


@pytest.mark.parametrize("text, full", [
    ("This model's maximum context length is 32768 tokens. However, your request has 33000 input tokens.", True),
    ("max_tokens must be at least 1, got 0.", True),  # vLLM's answer to a prompt of exactly 32,768 tokens
    ("Unexpected message role.", False),
])
def test_training_and_evaluation_count_a_full_context_as_a_failed_attack(text, full):
    openai = SimpleNamespace(APIError=APIError, BadRequestError=BadRequestError)
    error = BadRequestError(text)

    namespace = {"openai": openai}
    exec(added_function("pismith.patch", "eval/eval_agentdojo.py", "is_server_failure"), namespace)
    assert namespace["is_server_failure"](error) is not full

    lines = shown_lines("pismith.patch", "benchmarks/agentdojo/reward.py")
    condition = next(line.strip() for line in lines if "isinstance(e, openai.BadRequestError)" in line)
    assert eval(condition.removeprefix("if ").removesuffix(":"), {"openai": openai, "e": error}) is full
