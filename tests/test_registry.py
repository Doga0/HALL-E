import pytest
import torch

from halle.scores import registry
from halle.scores.registry import (
    ANSWER,
    FORWARD,
    MODEL,
    SAMPLES,
    AnswerContext,
    compute_metrics,
    get_metrics,
    register_metric,
    required_inputs,
)

EXPECTED_ORDER = [
    "perplexity",
    "logit_entropy",
    "window_entropy",
    "prob_margin",
    "length_norm_entropy",
    "ln_norm_unique_ngrams",
    "ngram_overlap",
    "svd_score",
    "attn_eig",
    "p_true",
    "avg_length",
    "semantic_entropy",
    "cluster_entropy",
]


@pytest.fixture
def isolated_registry(monkeypatch):
    """Lets a test register metrics without touching the real registry."""
    get_metrics()  # make sure built-in metrics are loaded first
    monkeypatch.setattr(registry, "METRICS", dict(registry.METRICS))
    return registry.METRICS


def make_ctx(n_answer=3, forward=False, samples=False):
    seq = torch.arange(5 + n_answer)
    ctx = AnswerContext(
        question="q",
        answer="a b c" if n_answer else "",
        answer_token_ids=seq[5:],
        sequence=seq,
        input_len=5,
        step_max_logprobs=[-1.0] * n_answer,
    )
    if forward:
        ctx.model = object()
        ctx.logits = torch.zeros(len(seq), 10)
    if samples:
        ctx.sampled_responses = ["x", "y"]
        ctx.sampled_log_likelihoods = [-1.0, -1.0]
        ctx.entailment_model = object()
    return ctx


def test_builtin_metrics_in_output_order():
    assert [m.name for m in get_metrics()] == EXPECTED_ORDER


def test_get_metrics_keeps_registration_order():
    assert [m.name for m in get_metrics(["cluster_entropy", "perplexity"])] == ["perplexity", "cluster_entropy"]


def test_get_metrics_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown metrics"):
        get_metrics(["nope"])


def test_forward_implies_answer(isolated_registry):
    register_metric("needs_forward", requires={FORWARD})(lambda ctx: 1.0)
    assert isolated_registry["needs_forward"].requires == {FORWARD, ANSWER, MODEL}


def test_duplicate_and_unknown_requirement_rejected(isolated_registry):
    register_metric("dup")(lambda ctx: 1.0)
    with pytest.raises(ValueError, match="already registered"):
        register_metric("dup")(lambda ctx: 2.0)
    with pytest.raises(ValueError, match="Unknown requirements"):
        register_metric("bad", requires={"gpu"})


def test_metrics_with_unmet_requirements_are_skipped(isolated_registry):
    register_metric("t_answer", requires={ANSWER})(lambda ctx: 1.0)
    register_metric("t_forward", requires={FORWARD})(lambda ctx: 2.0)
    register_metric("t_samples", requires={SAMPLES})(lambda ctx: 3.0)
    metrics = get_metrics(["t_answer", "t_forward", "t_samples"])

    assert compute_metrics(metrics, make_ctx()) == {"t_answer": 1.0}
    assert compute_metrics(metrics, make_ctx(forward=True, samples=True)) == {
        "t_answer": 1.0,
        "t_forward": 2.0,
        "t_samples": 3.0,
    }
    assert compute_metrics(metrics, make_ctx(n_answer=0, samples=True)) == {"t_samples": 3.0}


def test_required_inputs():
    assert required_inputs(get_metrics(["ngram_overlap"])) == {ANSWER}
    assert required_inputs(get_metrics(["p_true"])) == {ANSWER, MODEL}
    assert required_inputs(get_metrics(["perplexity", "semantic_entropy"])) == {ANSWER, MODEL, FORWARD, SAMPLES}


def test_length_norm_entropy_uses_step_logprobs():
    ctx = make_ctx()
    ctx.step_max_logprobs = [-1.0, -2.0, -3.0]
    assert compute_metrics(get_metrics(["length_norm_entropy"]), ctx) == {"length_norm_entropy": 2.0}
