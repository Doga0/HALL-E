"""Load a user's own question set from a local file (.jsonl, .json or .csv).

Each row needs a question; reference answers are optional (they are only stored as `ground_truth` for
labelling later). Accepted column names:

    question: "question", "prompt", "input"
    answers:  "answers", "answer", "ground_truth", "reference"   (optional)

`answers` may be a list or a single string. In CSV files several answers go in one cell separated by " | ".

    {"question": "What is the capital of France?", "answers": ["Paris"]}
"""

import csv
import json
import os

FILE_EXTENSIONS = (".jsonl", ".json", ".csv")
QUESTION_KEYS = ("question", "prompt", "input")
ANSWER_KEYS = ("answers", "answer", "ground_truth", "reference")
CSV_ANSWER_SEPARATOR = " | "


def looks_like_file(name: str) -> bool:
    return name.lower().endswith(FILE_EXTENSIONS)


def _read_rows(path: str) -> list[dict]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".jsonl":
        rows = []
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}, line {line_no}: invalid JSON ({e.msg}).") from None
        return rows
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a JSON list of objects.")
        return data
    if ext == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:  # utf-8-sig: files saved by Excel
            return list(csv.DictReader(f))
    raise ValueError(f"{path}: unsupported file type; use one of {', '.join(FILE_EXTENSIONS)}.")


def _first_key(row: dict, keys) -> str | None:
    return next((k for k in keys if k in row), None)


def _normalize_answers(value, is_csv: bool) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(a).strip() for a in value if str(a).strip()]
    text = str(value).strip()
    if not text:
        return []
    parts = text.split(CSV_ANSWER_SEPARATOR) if is_csv else [text]
    return [p.strip() for p in parts if p.strip()]


def load_file(path: str) -> list[dict]:
    """Reads a question file into the standard [{'question': str, 'answers': list of str}] format."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows = _read_rows(path)
    if not rows:
        raise ValueError(f"{path}: no rows found.")

    is_csv = path.lower().endswith(".csv")
    data = []
    for i, row in enumerate(rows, 1):
        where = f"{path}, row {i}"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected an object with a question field.")
        q_key = _first_key(row, QUESTION_KEYS)
        question = str(row[q_key]).strip() if q_key and row[q_key] is not None else ""
        if not question:
            raise ValueError(f"{where}: missing question (expected one of the fields {', '.join(QUESTION_KEYS)}).")
        a_key = _first_key(row, ANSWER_KEYS)
        data.append({"question": question, "answers": _normalize_answers(row.get(a_key), is_csv)})
    return data
