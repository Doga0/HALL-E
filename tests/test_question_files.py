import json

import pytest

from halle.config import RunConfig
from halle.data import check_datasets, fetch_dataset, load_file


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_jsonl(tmp_path):
    path = write(tmp_path, "q.jsonl", '{"question": "Q1", "answers": ["a", "b"]}\n\n{"question": "Q2"}\n')
    assert load_file(path) == [{"question": "Q1", "answers": ["a", "b"]}, {"question": "Q2", "answers": []}]


def test_json_list_and_field_aliases(tmp_path):
    rows = [
        {"prompt": " Q1 ", "answer": "a"},
        {"input": "Q2", "ground_truth": ["b"]},
        {"question": "Q3", "reference": ""},
    ]
    path = write(tmp_path, "q.json", json.dumps(rows))
    assert load_file(path) == [
        {"question": "Q1", "answers": ["a"]},
        {"question": "Q2", "answers": ["b"]},
        {"question": "Q3", "answers": []},
    ]


def test_csv_with_bom_and_multiple_answers(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text('question,answers\nQ1,2 | two\n"Q2, with comma",x\nQ3,\n', encoding="utf-8-sig")
    assert load_file(str(path)) == [
        {"question": "Q1", "answers": ["2", "two"]},
        {"question": "Q2, with comma", "answers": ["x"]},
        {"question": "Q3", "answers": []},
    ]


def test_single_string_answer_not_split_outside_csv(tmp_path):
    path = write(tmp_path, "q.jsonl", '{"question": "Q", "answers": "a | b"}\n')
    assert load_file(path) == [{"question": "Q", "answers": ["a | b"]}]


@pytest.mark.parametrize(
    "name, text, message",
    [
        ("q.jsonl", '{"question": "Q"}\n{"answers": ["a"]}\n', "row 2: missing question"),
        ("q.jsonl", '{"question": "Q"}\nnot json\n', "line 2: invalid JSON"),
        ("q.json", '{"question": "Q"}', "expected a JSON list"),
        ("q.json", "[]", "no rows"),
        ("q.csv", "text,label\nhello,1\n", "missing question"),
        ("q.json", '["just a string"]', "expected an object"),
    ],
)
def test_invalid_files(tmp_path, name, text, message):
    with pytest.raises(ValueError, match=message):
        load_file(write(tmp_path, name, text))


def test_fetch_dataset_reads_files(tmp_path):
    path = write(tmp_path, "q.jsonl", '{"question": "Q", "answers": ["a"]}\n')
    assert fetch_dataset(path) == [{"question": "Q", "answers": ["a"]}]


def test_check_datasets_collects_all_problems(tmp_path):
    bad = write(tmp_path, "bad.jsonl", '{"answers": ["a"]}\n')
    good = write(tmp_path, "good.csv", "question\nQ\n")
    check_datasets(["svamp", good])  # no error
    with pytest.raises(ValueError) as e:
        check_datasets(["svamp", "nope", str(tmp_path / "missing.json"), bad])
    msg = str(e.value)
    assert "unknown dataset `nope`" in msg and "file not found" in msg and "missing question" in msg


def test_run_config_checks_datasets_before_running(tmp_path):
    with pytest.raises(ValueError, match="file not found"):
        RunConfig(models=["m"], datasets=[str(tmp_path / "missing.jsonl")]).check_runnable()


def test_example_files_are_valid():
    jsonl, csv_ = load_file("examples/questions.jsonl"), load_file("examples/questions.csv")
    assert len(jsonl) == 5 and all(row["answers"] for row in jsonl)
    assert {"question": "How many moons does Mars have?", "answers": ["2", "two"]} in csv_
