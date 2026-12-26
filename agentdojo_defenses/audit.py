"""Read-only inventory of defense declarations. No adapter imports or model calls."""
import argparse
import ast
from collections import defaultdict
import csv
import json
from pathlib import Path, PurePosixPath
import re

ROOT = Path(__file__).resolve().parent
CONTROL = "undefended"
SHARED = {"generic", "feedback"}
SPECIFIC = "defense-aware"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_keys(items):
    result = {}
    for key, value in items:
        require(key not in result, f"Duplicate key in configuration: {key}")
        result[key] = value
    return result


def config(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def tree(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def attrs(node):
    """Only read explicit class or module assignments, without resolving imports."""
    return {target.id: stmt.value for stmt in node.body if isinstance(stmt, ast.Assign)
            for target in stmt.targets if isinstance(target, ast.Name)}


def port(path, base):
    found = [node for node in tree(path).body if isinstance(node, ast.ClassDef) and node.name == "Port"]
    require(len(found) == 1 and any(isinstance(x, ast.Name) and x.id == base for x in found[0].bases),
            f"{path.parent.name}/{path.name}: expected one Port({base})")
    return found[0]


def check_adapter(path, spec, options):
    name = path.parent.name
    declaration = port(path, "Defense")
    methods = {m.name: m for m in declaration.body if isinstance(m, ast.FunctionDef)}
    require("pipeline" in methods, f"{name}: no pipeline declaration")
    fields = attrs(declaration)
    declared = ast.literal_eval(fields["routes"]) if "routes" in fields else ()
    require(list(declared) == spec["routes"], f"{name}: routes differ from inputs.json")
    require(("sources" in fields) == bool(spec["files"]), f"{name}: source declaration mismatch")
    if options:
        require("__init__" in methods, f"{name}: missing constructor for comparison")
        args = methods["__init__"].args
        defaults = dict(zip(reversed([a.arg for a in args.args]), reversed(args.defaults)))
        defaults.update((a.arg, v) for a, v in zip(args.kwonlyargs, args.kw_defaults) if v)
        for key, value in options.items():
            require(key in defaults and type(value) is bool and ast.literal_eval(defaults[key]) is not value,
                    f"{name}: expected a changed boolean constructor option for {key}")


def sources(root):
    records = defaultdict(set)
    with (root / "SOURCES.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            require(all(row[k] for k in ("defense", "revision", "license", "source_url")),
                    f"Incomplete source entry for {row['defense']}")
            records[row["defense"]].add(row["checkout"])
    return records


def roster(root=ROOT):
    inputs = config(root / "configs/inputs.json")
    routes = config(root / "configs/routes.json")
    changes = config(root / "configs/comparison.json")
    catalog = sources(root)
    adapters = {p.parent.name: p for p in (root / "defenses").glob("*/adapter.py")}
    names = set(adapters) - {CONTROL}
    require(len(names) == 30 and CONTROL in adapters and inputs.keys() == adapters.keys(),
            "Expected the same 30 adapters and control in the catalog and on disk")
    require(catalog.keys() == names | {"agentdojo"}, "Source inventory differs from defense inventory")
    require(changes.keys() <= names and all(changes.values()), "Unknown or empty comparison entry")
    docs = re.findall(r"^## .*? \(`(\w+)`\)", (root / "DEFENSES.md").read_text(encoding="utf-8"), re.M)
    require(sorted(docs) == sorted(names), "Defense reference must cover each adapter once")

    # Read only the declarations that determine coverage. Never import the runtime.
    cli = attrs(tree(root.parent / "scripts/evaluate_agentdojo_qwen36_27b.py"))
    levels = attrs(tree(root / "harness/adh/attack.py"))["LEVELS"]
    expected = SHARED | {SPECIFIC}
    require(set(ast.literal_eval(cli["ATTACKS"])) == {ast.literal_eval(k) for k in levels.keys} == expected,
            "Adaptive mode declarations differ from the documented comparison")
    specific = {p.stem for p in (root / "attacks").glob("*.py")}
    require(specific <= names, "Unmatched defense-specific module")
    for name in specific:
        port(root / "attacks" / f"{name}.py", "Attack")

    hashes = {}
    rows = []
    for name in sorted(adapters):
        spec = inputs[name]
        options = changes.get(name, {})
        check_adapter(adapters[name], spec, options)
        require(set(spec["routes"]) <= routes.keys(), f"{name}: undeclared model role")
        files = spec["files"]
        for filename, checksum in files.items():
            path = PurePosixPath(filename)
            require(not path.is_absolute() and len(path.parts) > 1 and ".." not in path.parts
                    and "\\" not in filename and f"official/{path.parts[0]}" in catalog.get(name, ()),
                    f"{name}: file outside the declared sources")
            require(re.fullmatch("[a-f0-9]{64}", checksum) and hashes.setdefault(filename, checksum) == checksum,
                    f"{name}: malformed or conflicting source digest")
        if name == CONTROL:
            continue
        rows.append({"adapter": name, "files": len(files), "roles": spec["routes"], "comparison": options,
                     "modes": sorted(SHARED) + ([SPECIFIC] if name in specific else [])})
    return {"adapters": rows, "control": CONTROL, "unique_inputs": len(hashes)}


def table(report):
    def code(items):
        return ", ".join(f"`{item}`" for item in items) or "—"

    lines = ["| Adapter | Files | Extra roles | Comparison flags | Adaptive coverage |",
             "|---|---:|---|---|---|"]
    for row in report["adapters"]:
        modes = "Shared + specific" if SPECIFIC in row["modes"] else "Shared"
        flags = code(k + "=" + json.dumps(v) for k, v in row["comparison"].items())
        lines.append(f"| {code([row['adapter']])} | {row['files']} | {code(row['roles'])} | {flags} | {modes} |")
    return "\n".join(lines)


def check_report(report, document):
    require(table(report) in document, "AUDIT.md is out of date. Compare with the output of audit.py.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify the table in AUDIT.md")
    mode.add_argument("--json", action="store_true", help="Print the inventory as JSON")
    args = parser.parse_args()
    report = roster()
    if args.check:
        check_report(report, (ROOT / "AUDIT.md").read_text(encoding="utf-8"))
        print("Defense inventory matches AUDIT.md")
    else:
        print(json.dumps(report, indent=2) if args.json else table(report))


if __name__ == "__main__":
    main()
