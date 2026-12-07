"""End-to-end tests with a tiny random model from the Hugging Face Hub (needs network on first run)."""

import csv
import json
import math
import os

import pytest
import torch

import halle.generation as generation
import halle.pipeline as pl
import halle.scoring as scoring
from halle.config import RunConfig
from halle.data import fetch_dataset
from halle.schema import SCHEMA_VERSION, GenerationRecord, Record, read_records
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
    monkeypatch.setattr(generation, "fetch_dataset", lambda name: questions)


@pytest.fixture
def use_tiny_model(llm, monkeypatch):
    """Makes create_dataset use the already-loaded tiny model and the fake entailment model."""
    loads = []

    def init_model(name, **kwargs):
        loads.append(name)
        return llm

    monkeypatch.setattr(pl, "init_model", init_model)
    monkeypatch.setattr(pl, "EntailmentDeberta", FakeEntailment)
    return loads


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def generate(llm, path, **kw):
    args = dict(num_generations=2, num_samples=3)
    args.update(kw)
    generation.generate_dataset(llm, "svamp", str(path), **args)


def config(tmp_path, **kw):
    args = dict(
        models=[TINY_MODEL],
        datasets=["svamp"],
        num_samples=2,
        num_generations=2,
        output=str(tmp_path / "out" / "data.jsonl"),
    )
    args.update(kw)
    return RunConfig(**args)


# ----- generate stage -----


def test_generation_records(llm, tmp_path):
    path = tmp_path / "gen.jsonl"
    generate(llm, path)
    gens = read_records(str(path), GenerationRecord)
    assert [g.sample_index for g in gens] == [0, 1, 2]
    for g in gens:
        assert len(g.sampled_responses) == len(g.sampled_log_likelihoods) == 2
        assert len(g.answer_token_ids) == len(g.step_max_logprobs) > 0
        assert llm.tokenizer.decode(g.answer_token_ids, skip_special_tokens=True).strip() == g.response


def test_resumed_generation_equals_uninterrupted(llm, tmp_path):
    """Per-sample seeding: stopping and resuming must not change any sampled answer."""
    full, resumed = tmp_path / "full.jsonl", tmp_path / "resumed.jsonl"
    generate(llm, full, seed=1)
    generate(llm, resumed, seed=1, num_samples=1)
    generate(llm, resumed, seed=1)
    assert read(full) == read(resumed)


def test_seed_changes_samples_only(llm, tmp_path):
    generate(llm, tmp_path / "a.jsonl", seed=1, num_generations=4)
    generate(llm, tmp_path / "b.jsonl", seed=2, num_generations=4)
    a, b = read(tmp_path / "a.jsonl"), read(tmp_path / "b.jsonl")
    assert [r["response"] for r in a] == [r["response"] for r in b]  # greedy answer is seed-independent
    assert [r["sampled_responses"] for r in a] != [r["sampled_responses"] for r in b]


def test_greedy_answer_is_deterministic(llm):
    a = generation.generate_greedy(llm, "Hello?")
    torch.manual_seed(123)
    b = generation.generate_greedy(llm, "Hello?")
    assert a[1] == b[1]


# ----- score stage -----


def test_score_all_metrics(llm, tmp_path):
    gen_path, out = tmp_path / "gen.jsonl", tmp_path / "out.jsonl"
    generate(llm, gen_path, num_samples=2)
    gens = read_records(str(gen_path), GenerationRecord)
    scoring.score_generations(gens, get_metrics(), str(out), llm_wrapper=llm, entailment_model=FakeEntailment())

    rows = read(out)
    assert len(rows) == 2
    for i, row in enumerate(rows):
        rec = Record.from_json(json.dumps(row))
        assert rec.schema_version == SCHEMA_VERSION and rec.sample_index == i
        assert rec.generation_run_id == gens[i].run_id
        assert rec.response == gens[i].response and rec.sampled_responses == gens[i].sampled_responses
        assert len(rec.semantic_ids) == 2
        assert list(rec.metrics) == [m.name for m in get_metrics()]
        assert all(math.isfinite(v) for v in rec.metrics.values())


def test_score_without_model_runs_text_and_sampling_metrics(llm, tmp_path):
    gen_path, out = tmp_path / "gen.jsonl", tmp_path / "out.jsonl"
    generate(llm, gen_path, num_samples=1)
    gens = read_records(str(gen_path), GenerationRecord)
    scoring.score_generations(gens, get_metrics(), str(out), llm_wrapper=None, entailment_model=FakeEntailment())
    assert set(read(out)[0]["metrics"]) == {
        "length_norm_entropy",
        "ln_norm_unique_ngrams",
        "ngram_overlap",
        "avg_length",
        "semantic_entropy",
        "cluster_entropy",
    }


def test_score_rejects_wrong_model(llm, tmp_path):
    gen_path = tmp_path / "gen.jsonl"
    generate(llm, gen_path, num_samples=1)
    gens = read_records(str(gen_path), GenerationRecord)
    gens[0].model = "other/model"
    with pytest.raises(ValueError, match="loaded model"):
        scoring.score_generations(gens, get_metrics(), str(tmp_path / "out.jsonl"), llm_wrapper=llm)


# ----- CLI stages -----


def test_stage_all(tmp_path, use_tiny_model):
    cfg = config(tmp_path)
    pl.create_dataset(cfg, "all")

    runs, gens, rows = read(cfg.runs_file), read(cfg.generations_file), read(cfg.output)
    assert len(runs) == 1 and runs[0]["stage"] == "all"
    assert len(gens) == len(rows) == 2
    assert {r["run_id"] for r in rows} == {g["run_id"] for g in gens} == {runs[0]["run_id"]}
    assert use_tiny_model == [TINY_MODEL]  # model loaded once for both stages
    # CSV copy of the features is written automatically
    with open(cfg.csv_file, encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == len(rows)


def test_no_csv(tmp_path, use_tiny_model):
    cfg = config(tmp_path, csv=False)
    pl.create_dataset(cfg, "all")
    assert not os.path.exists(cfg.csv_file)


def test_stage_generate_then_score(tmp_path, use_tiny_model):
    cfg = config(tmp_path)
    pl.create_dataset(cfg, "generate")
    assert not (tmp_path / "out" / "data.jsonl").exists()
    pl.create_dataset(cfg, "score")

    runs = read(cfg.runs_file)
    assert [r["stage"] for r in runs] == ["generate", "score"]
    rows = read(cfg.output)
    assert len(rows) == 2
    assert {r["generation_run_id"] for r in rows} == {runs[0]["run_id"]}
    assert {r["run_id"] for r in rows} == {runs[1]["run_id"]}


def test_score_stage_skips_model_when_not_needed(tmp_path, use_tiny_model):
    cfg = config(tmp_path)
    pl.create_dataset(cfg, "generate")
    use_tiny_model.clear()

    pl.create_dataset(config(tmp_path, metrics=["ngram_overlap", "cluster_entropy"]), "score")
    assert use_tiny_model == []  # no LLM loaded
    assert all(set(r["metrics"]) == {"ngram_overlap", "cluster_entropy"} for r in read(cfg.output))


def test_new_metric_on_existing_generations(tmp_path, use_tiny_model):
    """Re-scoring into a new file reuses the saved answers instead of generating again."""
    cfg = config(tmp_path, metrics=["avg_length"])
    pl.create_dataset(cfg, "all")
    gens_before = read(cfg.generations_file)

    rescored = config(
        tmp_path, metrics=["perplexity"], generations=cfg.generations_file, output=str(tmp_path / "rescored.jsonl")
    )
    pl.create_dataset(rescored, "score")
    assert read(cfg.generations_file) == gens_before
    assert [list(r["metrics"]) for r in read(rescored.output)] == [["perplexity"]] * 2


def test_model_from_local_directory(llm, tmp_path):
    """A user's own model saved with save_pretrained can be tested by path."""
    local = tmp_path / "my-model"
    llm.model.save_pretrained(local)
    llm.tokenizer.save_pretrained(local)
    local_llm = pl.init_model(str(local), max_new_tokens=8)

    path = tmp_path / "gen.jsonl"
    generate(local_llm, path, num_samples=1, num_generations=0)
    gen = read_records(str(path), GenerationRecord)[0]
    assert gen.model == str(local)
    assert gen.response == generation.generate_greedy(llm, gen.question)[0]  # same weights, same answer


def test_question_file_end_to_end(tmp_path, use_tiny_model, monkeypatch):
    monkeypatch.setattr(generation, "fetch_dataset", fetch_dataset)  # the real loader, not the fake dataset
    questions = tmp_path / "my_questions.csv"
    questions.write_text("question,answers\nWhat is 2+2?,4 | four\nName a color.,\n", encoding="utf-8")
    cfg = config(tmp_path, datasets=[str(questions)], num_samples=None)
    pl.create_dataset(cfg, "all")

    rows = read(cfg.output)
    assert [r["question"] for r in rows] == ["What is 2+2?", "Name a color."]
    assert [r["ground_truth"] for r in rows] == [["4", "four"], []]
    assert {r["dataset"] for r in rows} == {str(questions)}


def test_score_stage_without_generations_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="generate stage"):
        pl.create_dataset(config(tmp_path), "score")
