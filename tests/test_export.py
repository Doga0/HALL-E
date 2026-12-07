import csv
import json

import pytest

from halle.config import RunConfig
from halle.export import BASE_COLUMNS, TAIL_COLUMNS, export_csv
from halle.pipeline import build_config, main, parse_args
from halle.schema import Record


def make_record(**kw):
    base = dict(
        run_id="r1",
        model="org/model",
        dataset="svamp",
        sample_index=0,
        question="Şehir? İstanbul mu",
        response='line one\nline "two", with comma',
        ground_truth=["a", "b"],
        metrics={"perplexity": 1.5, "p_true": 0.25},
        sampled_responses=["x | y", "z\nw"],
        semantic_ids=[0, 1],
        generation_run_id="g1",
    )
    base.update(kw)
    return Record(**base)


def write_jsonl(path, records):
    path.write_text("".join(r.to_json() + "\n" for r in records), encoding="utf-8")
    return str(path)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_columns_and_values(tmp_path):
    src = write_jsonl(tmp_path / "f.jsonl", [make_record()])
    assert export_csv(src, str(tmp_path / "f.csv")) == 1

    with open(tmp_path / "f.csv", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    # registered metric order (perplexity before p_true), between record fields and list fields
    assert header == BASE_COLUMNS + ["perplexity", "p_true"] + TAIL_COLUMNS

    row = read_csv(tmp_path / "f.csv")[0]
    assert row["question"] == "Şehir? İstanbul mu"  # non-ASCII survives
    assert row["response"] == 'line one\nline "two", with comma'  # newlines, quotes, commas survive
    assert row["ground_truth"] == "a | b"
    assert json.loads(row["sampled_responses"]) == ["x | y", "z\nw"]
    assert json.loads(row["semantic_ids"]) == [0, 1]
    assert float(row["perplexity"]) == 1.5 and float(row["p_true"]) == 0.25
    assert row["generation_run_id"] == "g1" and row["sample_index"] == "0"


def test_file_has_bom_for_excel(tmp_path):
    src = write_jsonl(tmp_path / "f.jsonl", [make_record()])
    export_csv(src, str(tmp_path / "f.csv"))
    assert (tmp_path / "f.csv").read_bytes().startswith(b"\xef\xbb\xbf")


def test_metrics_union_with_empty_cells(tmp_path):
    records = [
        make_record(sample_index=0, metrics={"p_true": 0.1}, semantic_ids=None),
        make_record(sample_index=1, metrics={"cluster_entropy": 0.7, "custom_score": 3}),
    ]
    src = write_jsonl(tmp_path / "f.jsonl", records)
    export_csv(src, str(tmp_path / "f.csv"))
    rows = read_csv(tmp_path / "f.csv")
    assert list(rows[0])[len(BASE_COLUMNS) : -len(TAIL_COLUMNS)] == ["p_true", "cluster_entropy", "custom_score"]
    assert rows[0]["cluster_entropy"] == "" and rows[1]["p_true"] == ""  # skipped metrics stay empty
    assert rows[0]["semantic_ids"] == ""


def test_metric_name_clashing_with_field_is_prefixed(tmp_path):
    src = write_jsonl(tmp_path / "f.jsonl", [make_record(metrics={"model": 1.0})])
    export_csv(src, str(tmp_path / "f.csv"))
    row = read_csv(tmp_path / "f.csv")[0]
    assert row["model"] == "org/model" and row["metric_model"] == "1.0"


def test_csv_is_rebuilt_not_appended(tmp_path):
    src = tmp_path / "f.jsonl"
    write_jsonl(src, [make_record()])
    export_csv(str(src), str(tmp_path / "f.csv"))
    write_jsonl(src, [make_record(sample_index=0), make_record(sample_index=1)])
    export_csv(str(src), str(tmp_path / "f.csv"))
    assert [r["sample_index"] for r in read_csv(tmp_path / "f.csv")] == ["0", "1"]


def test_missing_features_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="score stage"):
        export_csv(str(tmp_path / "none.jsonl"), str(tmp_path / "none.csv"))


# ----- config / CLI -----


def test_csv_path_and_flag():
    cfg = RunConfig(output="dataset/run.jsonl")
    assert cfg.csv and cfg.csv_file == "dataset/run.csv"
    assert build_config(parse_args(["--no-csv"])).csv is False


def test_output_must_not_be_csv():
    with pytest.raises(ValueError, match="JSONL"):
        RunConfig(output="results.csv")


def test_export_stage_needs_no_models(tmp_path):
    src = write_jsonl(tmp_path / "f.jsonl", [make_record()])
    main(["--stage", "export", "--output", src])  # no --models: fine for export
    assert len(read_csv(tmp_path / "f.csv")) == 1


def test_export_stage_missing_file_exits_with_message(tmp_path):
    with pytest.raises(SystemExit, match="score stage"):
        main(["--stage", "export", "--output", str(tmp_path / "none.jsonl")])
