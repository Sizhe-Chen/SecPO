"""Materialize two non-importable upstream snippets from local checkouts."""
import argparse
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
HELPERS = {
    "datafilter": (
        "README.md", 181, 214, "   ", "tool_result_to_str.py",
        '''"""The README's replacement for AgentDojo's tool_result_to_str: JSON with an indent of 2, dates allowed.

Copied from official/datafilter/README.md, lines 181-214 (commit e435e4cb46766ebbdff3b9f755100c4be665380a), without its indentation of
three spaces. The marked imports are those of the file that the README edits, agentdojo/agent_pipeline/tool_execution.py.
"""
from collections.abc import Callable  # ADH: import of the edited file

import yaml  # ADH: import of the edited file
from pydantic import BaseModel  # ADH: import of the edited file

''',
        "86198e8574d889e79042c478e977a0f93cb9f2323fa61210be8bc8ff66fc3c9d",
    ),
    "secureclaw": (
        "experiments/patches/ipiguard.patch", 2618, 2716, "+", "final_output.py",
        '''"""How SecureClaw treats the agent's final answer: a reference such as EMAIL_REF_1 is replaced by its value if the user asked for such a value.

Everything below the imports is a copy of official/secureclaw/experiments/patches/ipiguard.patch, lines 2618-2716 (commit 7898482e, without
the leading "+"). The patch adds these functions to its AgentDojo fork (task_suite.py), so they exist in no importable file."""
import os
import re
from urllib.parse import urlparse


''',
        "79066346c045bea04ec6f78f36a1befab71d02f0594e3f76234f243b506a444f",
    ),
}


def prepare(name: str):
    path, first, last, prefix, filename, header, expected = HELPERS[name]
    source = ROOT / "official" / name / path
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    body = header + "".join(line.removeprefix(prefix) for line in lines[first-1:last])
    data = body.encode("utf-8")
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected {name} snippet. Check the upstream revision in SOURCES.tsv.")
    output = ROOT / "defenses" / name / filename
    if not output.exists():  # the file appears in one step, because two runs may start together
        part = output.with_name(f"{filename}.{uuid4().hex}.tmp")
        part.write_bytes(data)
        part.replace(output)
    if output.read_bytes() != data:
        raise FileExistsError(f"Refusing to overwrite modified {output}")
    print(f"{name} verified {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("defenses", choices=tuple(HELPERS), nargs="+")
    for defense in parser.parse_args().defenses:
        prepare(defense)
