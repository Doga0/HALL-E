"""End-to-end tests with a tiny random model from the Hugging Face Hub (needs network on first run)."""
import json
import math

import pytest
import torch

import halle.pipeline as pl
from halle.config import RunConfig
from halle.schema import SCHEMA_VERSION, Record
from halle.scores import get_metrics

pytestmark = pytest.mark.integration

TINY_MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


class FakeEntailment:
    def check_implication(self, a, b, *args, **kwargs):
        return 2 if a[:5] == b[:5] else 1


@pytest.fixture(scope="module")
def llm():
    return pl.init_model(TINY_MODEL, max_new_tokens=8)


@pytest.fixture(autouse=True)
def fake_dataset(monkeypatch):
    questions = [{"question": f"What is {i}+{i}?", "answers": [str(2 * i)]} for i in range(3)]
    monkeypatch.setattr(pl, "fetch_dataset", lambda name: questions)


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def run(llm, out, **kw):
    args = dict(num_generations=2, num_samples=3, save_file=str(out))
    args.update(kw)
    pl.compute_scores(llm, "svamp", FakeEntailment(), **args)


def test_all_metrics_written(llm, tmp_path):
    out = tmp_path / "out.jsonl"
    pl.compute_scores(llm, "svamp", FakeEntailment(), num_generations=3, num_samples=2, save_file=str(out))

    rows = read(out)
    assert len(rows) == 2
    for i, row in enumerate(rows):
        assert row["schema_version"] == SCHEMA_VERSION and row["sample_index"] == i
        Record.from_json(json.dumps(row))  # matches the schema
        assert row["model"] == TINY_MODEL and row["dataset"] == "svamp"
        assert len(row["sampled_responses"]) == 3
        assert len(row["semantic_ids"]) == 3
        assert list(row["metrics"]) == [m.name for m in get_metrics()]
        assert all(math.isfinite(v) for v in row["metrics"].values())


def test_resume_skips_done_samples(llm, tmp_path):
    out = str(tmp_path / "out.jsonl")
    pl.compute_scores(llm, "svamp", FakeEntailment(), num_generations=0, num_samples=2, save_file=out)
    pl.compute_scores(llm, "svamp", FakeEntailment(), num_generations=0, num_samples=3, save_file=out)
    assert [r["question"] for r in read(out)] == ["What is 0+0?", "What is 1+1?", "What is 2+2?"]


def test_resumed_run_equals_uninterrupted_run(llm, tmp_path):
    """Per-sample seeding: stopping and resuming must not change any sampled answer."""
    full, resumed = tmp_path / "full.jsonl", tmp_path / "resumed.jsonl"
    run(llm, full, seed=1)
    run(llm, resumed, seed=1, num_samples=1)
    run(llm, resumed, seed=1)

    def strip(rows):
        return [{k: v for k, v in r.items() if k != "run_id"} for r in rows]

    assert strip(read(full)) == strip(read(resumed))


def test_seed_changes_samples(llm, tmp_path):
    run(llm, tmp_path / "a.jsonl", seed=1, num_generations=4)
    run(llm, tmp_path / "b.jsonl", seed=2, num_generations=4)
    a, b = read(tmp_path / "a.jsonl"), read(tmp_path / "b.jsonl")
    assert [r["response"] for r in a] == [r["response"] for r in b]  # greedy answer is seed-independent
    assert [r["sampled_responses"] for r in a] != [r["sampled_responses"] for r in b]


def test_create_dataset_logs_run(llm, tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "init_model", lambda *a, **k: llm)
    monkeypatch.setattr(pl, "EntailmentDeberta", FakeEntailment)
    cfg = RunConfig(models=[TINY_MODEL], datasets=["svamp"], num_samples=2, num_generations=2,
                    output=str(tmp_path / "out" / "data.jsonl"))
    pl.create_dataset(cfg)

    runs = read(cfg.runs_file)
    rows = read(cfg.output)
    assert len(runs) == 1 and runs[0]["config"]["num_samples"] == 2
    assert len(rows) == 2 and {r["run_id"] for r in rows} == {runs[0]["run_id"]}


def test_metric_selection_skips_unneeded_work(llm, tmp_path, monkeypatch):
    def no_forward(*args, **kwargs):
        raise AssertionError("forward pass should not run")

    monkeypatch.setattr(pl, "run_forward", no_forward)
    out = tmp_path / "out.jsonl"
    pl.compute_scores(
        llm, "svamp", None, num_generations=0, num_samples=1, save_file=str(out),
        metrics=["ngram_overlap", "avg_length"],
    )
    row = read(out)[0]
    assert set(row["metrics"]) == {"ngram_overlap", "avg_length"}
    assert "semantic_ids" not in row


def test_greedy_answer_is_deterministic(llm):
    a = pl.generate_greedy(llm, "Hello?")
    torch.manual_seed(123)
    b = pl.generate_greedy(llm, "Hello?")
    assert torch.equal(a.sequence, b.sequence)
