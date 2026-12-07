"""End-to-end tests with a tiny random model from the Hugging Face Hub (needs network on first run)."""
import json
import math

import pytest
import torch

import halle.pipeline as pl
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


def test_all_metrics_written(llm, tmp_path):
    out = tmp_path / "out.jsonl"
    pl.compute_scores(llm, "svamp", FakeEntailment(), num_generations=3, num_samples=2, save_file=str(out))

    rows = read(out)
    assert len(rows) == 2
    for row in rows:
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
