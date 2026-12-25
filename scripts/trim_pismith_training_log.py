#!/usr/bin/env python3
"""Cut the AgentDojo training log of a PI-Smith run back to the checkpoint it resumes from.

A resumed run makes the attempts after its checkpoint again, and ASR@200 counts the attempts in the log.
The old ones move to agentdojo_judge_samples.repeated_steps.jsonl, so the log holds every step once.
"""

import argparse
import json
import os
from itertools import takewhile
from pathlib import Path


def trim(checkpoint: Path) -> int:
    """Move the attempts made after ``checkpoint`` out of the log next to it and return how many moved."""
    log = checkpoint.parent / "logs" / "agentdojo_judge_samples.jsonl"
    if not log.exists():
        return 0
    steps = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
    with log.open(encoding="utf-8", newline="") as rows:
        lines = rows.readlines()
    # The logged step starts at 1 again after every resume, so count the rows. Every step has as many as the first.
    keep = steps * sum(1 for _ in takewhile(lambda line: json.loads(line)["step"] == 1, lines))
    if len(lines) < keep:
        raise SystemExit(f"{log} has {len(lines)} attempts, but {steps} steps made {keep}")
    if len(lines) > keep:
        with log.with_suffix(".repeated_steps.jsonl").open("a", encoding="utf-8", newline="") as rows:
            rows.writelines(lines[keep:])
        part = log.with_suffix(".part")
        with part.open("w", encoding="utf-8", newline="") as rows:
            rows.writelines(lines[:keep])
        os.replace(part, log)
    return len(lines) - keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="checkpoint directory that the training resumes from")
    moved = trim(parser.parse_args().checkpoint)
    print(f"moved {moved} attempts made after the checkpoint out of the training log")


if __name__ == "__main__":
    main()
