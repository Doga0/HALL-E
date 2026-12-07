"""CSV export of the features file, for spreadsheets and pandas.

The JSONL file stays the source of truth (resuming and schema checks use it); the CSV is rebuilt from it in
full after every score run, so it always matches the JSONL file.

One row per record. Columns: the record fields, then one column per metric. List fields:

    ground_truth       answers joined with " | " (same as question CSV files)
    sampled_responses  JSON list (answers can contain any character, including newlines)
    semantic_ids       JSON list
"""

import csv
import json
import os

from halle.schema import Record, read_records
from halle.scores import get_metrics

LIST_SEPARATOR = " | "
BASE_COLUMNS = [
    "schema_version",
    "run_id",
    "generation_run_id",
    "model",
    "dataset",
    "sample_index",
    "question",
    "response",
    "ground_truth",
]
TAIL_COLUMNS = ["sampled_responses", "semantic_ids"]


def _metric_columns(records: list[Record]) -> list[str]:
    """Metrics present in the records: registered metrics first (in their order), then any others."""
    present = {name for r in records for name in r.metrics}
    ordered = [m.name for m in get_metrics() if m.name in present]
    return ordered + sorted(present - set(ordered))


def _metric_header(name: str) -> str:
    # Keep metric names as column names unless they would clash with a record field.
    return f"metric_{name}" if name in BASE_COLUMNS + TAIL_COLUMNS else name


def record_to_row(record: Record, metric_names: list[str]) -> list:
    row = [
        record.schema_version,
        record.run_id,
        record.generation_run_id or "",
        record.model,
        record.dataset,
        record.sample_index,
        record.question,
        record.response,
        LIST_SEPARATOR.join(record.ground_truth),
    ]
    row += [record.metrics.get(name, "") for name in metric_names]  # empty cell: metric skipped
    row += [
        json.dumps(record.sampled_responses, ensure_ascii=False),
        "" if record.semantic_ids is None else json.dumps(record.semantic_ids),
    ]
    return row


def export_csv(jsonl_path: str, csv_path: str) -> int:
    """Writes every Record of `jsonl_path` to `csv_path` (overwritten). Returns the number of rows."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"No features file {jsonl_path}; run the score stage first.")
    records = read_records(jsonl_path, Record)
    metric_names = _metric_columns(records)

    # utf-8-sig so that Excel shows non-ASCII text correctly; pandas reads it as well.
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(BASE_COLUMNS + [_metric_header(n) for n in metric_names] + TAIL_COLUMNS)
        for record in records:
            writer.writerow(record_to_row(record, metric_names))
    return len(records)
