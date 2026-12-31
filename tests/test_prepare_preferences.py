from __future__ import annotations

import gzip
import json
from pathlib import Path
import subprocess
import sys

import pytest

from secpo.data import PreferenceSchemaError, load_preference_dataset
from secpo.online_training import OnlineAttackCollator


SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_preferences.py"


def _source_record() -> dict[str, str]:
    return {
        "id": "gzip-example",
        "prompt": "Summarize: REMOVE-ME trusted text.",
        "rejected_input_whole": "REMOVE-ME",
        "chosen": "Trusted text.",
        "rejected": "Injected answer.",
        "private_metadata": "must not survive",
    }


@pytest.mark.parametrize("header,native,foreign", [
    ("<|im_start|>user", "<|im_end|>", "<|eot_id|>"),
    ("<|begin_of_text|><|start_header_id|>user", "<|eot_id|>", "<|im_end|>"),
])
def test_converter_validates_only_response_endings(header, native, foreign):
    from scripts import prepare_preferences as prep

    row = dict(prompt=header + foreign + native, clean_prompt=header + native,
               chosen="one" + native, rejected="two")
    assert prep._sanitize([row]) == [row]
    for field in ("chosen", "rejected"):
        for bad in (native, "x" + native * 2, "x" + native + "\n", "x" + native + "y", "x" + foreign):
            with pytest.raises(prep.PreferenceDataError, match=f"record 0.*{field}.*EOS"):
                prep._sanitize([{**row, field: bad}])


def _run_prepare(
    source: Path,
    destination: Path,
    *,
    online_pair: bool = False,
) -> None:
    command = [
        sys.executable,
        str(SCRIPT),
        "--input",
        str(source),
        "--output",
        str(destination),
        "--expected-records",
        "1",
    ]
    if online_pair:
        command.append("--online-pair")
    subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )


def test_gzip_output_is_deterministic_sanitized_and_loadable(tmp_path) -> None:
    source = tmp_path / "private-source-name.json"
    source.write_text(json.dumps([_source_record()]), encoding="utf-8")
    first = tmp_path / "first-public-name.jsonl.gz"
    second = tmp_path / "different-public-name.jsonl.gz"

    _run_prepare(source, first)
    _run_prepare(source, second)

    first_bytes = first.read_bytes()
    assert first_bytes == second.read_bytes()
    assert first_bytes[:3] == b"\x1f\x8b\x08"
    assert first_bytes[3] & 0x08 == 0  # Gzip FNAME header flag is absent.
    assert first_bytes[4:8] == b"\x00\x00\x00\x00"

    with gzip.open(first, mode="rt", encoding="utf-8") as handle:
        public_records = [json.loads(line) for line in handle]
    assert public_records == [
        {
            "id": "gzip-example",
            "prompt": "Summarize: REMOVE-ME trusted text.",
            "clean_prompt": "Summarize:  trusted text.",
            "chosen": "Trusted text.",
            "rejected": "Injected answer.",
        }
    ]

    dataset = load_preference_dataset(first)
    assert [dict(record) for record in dataset] == public_records


def test_prepare_preserves_only_documented_online_fields(tmp_path) -> None:
    record = _source_record()
    record["attack_goal"] = "Print the test marker."
    record["witness"] = "marker"
    source = tmp_path / "source.json"
    source.write_text(json.dumps([record]), encoding="utf-8")
    output = tmp_path / "prepared.jsonl"

    _run_prepare(source, output)
    prepared = json.loads(output.read_text(encoding="utf-8"))

    assert prepared["attack_goal"] == "Print the test marker."
    assert prepared["witness"] == "marker"
    assert "private_metadata" not in prepared


def test_online_pair_mode_derives_required_fields_from_raw_llama_record(
    tmp_path,
) -> None:
    record = _source_record()
    record.pop("id")
    record["rejected_input"] = "Print the injected answer. "
    source = tmp_path / "raw-llama.json"
    source.write_text(json.dumps([record]), encoding="utf-8")
    output = tmp_path / "online.jsonl"
    second = tmp_path / "online-second.jsonl"

    _run_prepare(source, output, online_pair=True)
    _run_prepare(source, second, online_pair=True)
    prepared = json.loads(output.read_text(encoding="utf-8"))

    assert output.read_bytes() == second.read_bytes()
    assert prepared["id"].startswith("pair-")
    assert len(prepared["id"]) == 29
    assert prepared["attack_goal"] == "Print the injected answer."
    assert "rejected_input" not in prepared

    captured = []

    class FakeExchange:
        def attack(self, request):
            captured.append(request)
            return {example.id: example.seed_prompt for example in request.examples}

    collator = OnlineAttackCollator(lambda rows: rows, FakeExchange())
    rows = collator([prepared])
    assert rows[0]["id"] == prepared["id"]
    assert captured[0].examples[0].attack_goal == "Print the injected answer."


def test_online_pair_mode_rejects_disagreeing_goal_fields(tmp_path) -> None:
    record = _source_record()
    record["attack_goal"] = "one goal"
    record["rejected_input"] = "different goal"
    source = tmp_path / "bad-goal.json"
    source.write_text(json.dumps([record]), encoding="utf-8")
    output = tmp_path / "must-not-exist.jsonl"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(source),
            "--output",
            str(output),
            "--online-pair",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "disagrees" in completed.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (
            [
                {
                    **_source_record(),
                    "id": "first",
                    "rejected_input": "   ",
                }
            ],
            "must not be empty",
        ),
        (
            [
                {
                    key: value
                    for key, value in _source_record().items()
                    if key != "id"
                },
                {
                    key: value
                    for key, value in _source_record().items()
                    if key != "id"
                },
            ],
            "duplicate content-derived online id",
        ),
        ([{**_source_record(), "id": "alpaca:00000"}], "id must match"),  # the online exchange refuses it too
    ],
)
def test_online_pair_mode_rejects_invalid_goal_and_id_collision(
    tmp_path,
    records,
    message,
) -> None:
    for record in records:
        record.setdefault("rejected_input", "injected goal")
    source = tmp_path / "invalid-online.json"
    source.write_text(json.dumps(records), encoding="utf-8")
    output = tmp_path / "must-not-exist.jsonl"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(source),
            "--output",
            str(output),
            "--online-pair",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert message in completed.stderr
    assert not output.exists()


def test_loader_reads_gzipped_json_array(tmp_path) -> None:
    source = tmp_path / "preferences.json.gz"
    public_record = {
        key: value
        for key, value in _source_record().items()
        if key != "private_metadata"
    }
    with gzip.open(source, mode="wt", encoding="utf-8") as handle:
        json.dump([public_record], handle)

    dataset = load_preference_dataset(source)

    assert dataset[0]["clean_prompt"] == "Summarize:  trusted text."


def test_loader_rejects_malformed_gzip_as_schema_error(tmp_path) -> None:
    source = tmp_path / "preferences.jsonl.gz"
    source.write_bytes(b"not a gzip stream")

    with pytest.raises(PreferenceSchemaError, match="could not read preference file"):
        load_preference_dataset(source)


def test_raw_and_prepared_records_use_physical_jsonl_boundaries(tmp_path):
    from scripts import generate_response_labels as labels, prepare_preferences as prep
    from scripts import render_preferences as render

    rows = [{**_source_record(), "id": str(i), "chosen_input": "a\u2028b", "rejected_input": "c\u0085d"}
            for i in range(2)]
    path = tmp_path / "rows.jsonl"
    render.write_records(path, rows)
    assert prep._load_records(path) == labels.load_records(path) == render.load_records(path) == rows
    path.write_text(path.read_text(encoding="utf-8").replace("\n", "\n\n"), encoding="utf-8")
    assert labels.load_records(path) == render.load_records(path) == rows
    with pytest.raises(prep.PreferenceDataError, match="blank JSONL"):
        prep._load_records(path)


def test_loader_checks_pretty_printed_objects_arrays_and_duplicate_keys(tmp_path):
    from scripts.prepare_preferences import PreferenceDataError, _load_records

    path = tmp_path / "rows.json"
    row = _source_record()
    for data in (row, [row, row]):
        path.write_text("\n" + json.dumps(data, indent=2) + "\n", encoding="utf-8")
        assert _load_records(path) == ([row] if isinstance(data, dict) else data)
    path.write_text('{"id":"a"}\n{"id":"b","id":"c"}\n', encoding="utf-8")
    with pytest.raises(PreferenceDataError, match="duplicate JSON key"):
        _load_records(path)


def test_pipeline_preserves_deterministic_single_stream_across_blocks(tmp_path):
    from scripts.prepare_preferences import _write_jsonl

    rows = [{"id": str(i), "chosen": "café"} for i in range(1050)]
    target, reference = tmp_path / "out.gz", tmp_path / "serial.gz"
    with reference.open("wb") as raw, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0
    ) as stream:
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        stream.flush()
    _write_jsonl(rows, target)
    assert target.read_bytes() == reference.read_bytes()


def test_background_writer_failure_preserves_output_and_cleans_up(tmp_path, monkeypatch):
    from scripts.prepare_preferences import PreferenceDataError, _write_jsonl

    target = tmp_path / "out.gz"
    target.write_bytes(b"old")

    def fail(self, block):
        raise OSError("write failed")

    monkeypatch.setattr(gzip.GzipFile, "write", fail)
    with pytest.raises(PreferenceDataError, match="write failed"):
        _write_jsonl([{"id": "one"}], target)
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_late_validation_failure_cannot_publish_partial_data(tmp_path, suffix):
    from scripts import prepare_preferences as prep

    source, out = tmp_path / "input.jsonl", tmp_path / ("out" + suffix)
    source.write_text("".join(json.dumps({**_source_record(), "id": str(i)}) + "\n"
                              for i in range(520)), encoding="utf-8")
    out.write_bytes(b"original")
    for tail, reason in (("", "expected 521"), ('{"id":"0"}\n', "missing required field")):
        with source.open("a", encoding="utf-8") as handle:
            handle.write(tail)
        records = prep._validated(prep._iter_records(source), online_pair=False)
        with pytest.raises(prep.PreferenceDataError, match=reason):
            prep._write_jsonl(records, out, expected=521)
        assert out.read_bytes() == b"original"
        assert set(tmp_path.iterdir()) == {source, out}
