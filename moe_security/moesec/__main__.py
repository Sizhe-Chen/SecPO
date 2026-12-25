"""python -m moesec COMMAND: describe, pairs, train, export, evaluation, sep, rank-layers, routing or phases. Each explains itself with --help."""

import importlib
import sys

COMMANDS = {"describe": "describe", "pairs": "pairs", "train": "train", "export": "export", "rank-layers": "rank_layers",
            "routing": "routing", "phases": "phases", "evaluation": "evaluation", "sep": "answers"}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(__doc__)
    importlib.import_module(f".{COMMANDS[sys.argv[1]]}", __package__).main(sys.argv[2:])


if __name__ == "__main__":
    main()
