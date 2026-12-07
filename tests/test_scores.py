import math

import numpy as np
import pytest
import torch

from halle.scores import (
    cluster_assignment_entropy,
    get_attn_eig_prod,
    get_internal_ngram_overlap,
    get_length_normalized_entropy,
    get_length_normalized_unique_ngrams,
    get_length_statistics,
    get_semantic_ids,
    get_svd_eval,
    logit_entropy,
    logsumexp_by_id,
    perplexity,
    predictive_entropy_rao,
    probability_margin,
    step_max_logprobs,
    window_logit_entropy,
)

V = 50  # vocab size
L = 8  # sequence length
SPAN = [(3, L)]  # answer tokens are positions 3..7


@pytest.fixture
def uniform_logits():
    return [torch.zeros(L, V)]


@pytest.fixture
def peaked_logits():
    """Each position puts almost all mass on token (position + 1) % V."""
    logits = torch.full((L, V), -1e4)
    for t in range(L):
        logits[t, (t + 1) % V] = 0.0
    return [logits]


@pytest.fixture
def token_ids():
    # Token at position t is t % V, so position t-1 (peaked on t) predicts it exactly.
    return [torch.arange(L).unsqueeze(0)]


# ----- logit scores -----


def test_perplexity_uniform_is_vocab_size(uniform_logits, token_ids):
    assert perplexity(uniform_logits, token_ids, SPAN)[0] == pytest.approx(V, rel=1e-4)


def test_perplexity_perfect_prediction_is_one(peaked_logits, token_ids):
    assert perplexity(peaked_logits, token_ids, SPAN)[0] == pytest.approx(1.0, abs=1e-4)


def test_logit_entropy_uniform_is_log_vocab(uniform_logits):
    assert logit_entropy(uniform_logits, SPAN)[0] == pytest.approx(math.log(V), rel=1e-4)


def test_logit_entropy_peaked_is_zero(peaked_logits):
    assert logit_entropy(peaked_logits, SPAN)[0] == pytest.approx(0.0, abs=1e-4)


def test_logit_entropy_uses_logits_that_predict_the_answer():
    # Only the position *before* the answer span is uncertain: it predicts the first answer token.
    logits = torch.full((L, V), -1e4)
    logits[:, 0] = 0.0
    logits[SPAN[0][0] - 1] = 0.0
    expected = math.log(V) / (SPAN[0][1] - SPAN[0][0])
    assert logit_entropy([logits], SPAN)[0] == pytest.approx(expected, rel=1e-4)


def test_window_entropy_picks_max_window():
    logits = torch.full((L, V), -1e4)
    logits[:, 0] = 0.0
    logits[SPAN[0][0] - 1] = 0.0  # first answer token is fully uncertain
    # Window of width 2 containing that token has mean entropy log(V) / 2.
    assert window_logit_entropy([logits], SPAN, w=2)[0] == pytest.approx(math.log(V) / 2, rel=1e-4)


def test_window_entropy_short_span_falls_back_to_mean(uniform_logits):
    assert window_logit_entropy(uniform_logits, SPAN, w=100)[0] == pytest.approx(math.log(V), rel=1e-4)


def test_probability_margin(uniform_logits, peaked_logits):
    assert probability_margin(uniform_logits, SPAN)[0] == pytest.approx(0.0, abs=1e-6)
    assert probability_margin(peaked_logits, SPAN)[0] == pytest.approx(1.0, abs=1e-4)


def test_probability_margin_empty_span(uniform_logits):
    assert probability_margin(uniform_logits, [(3, 3)])[0] == 0.0


def test_length_normalized_entropy():
    uniform_steps = [torch.zeros(1, V) for _ in range(4)]
    assert get_length_normalized_entropy(uniform_steps, [4]) == pytest.approx(math.log(V), rel=1e-4)
    # Steps beyond num_tokens are ignored.
    assert get_length_normalized_entropy(uniform_steps, [2]) == pytest.approx(math.log(V), rel=1e-4)


def test_step_max_logprobs_matches_length_normalized_entropy():
    torch.manual_seed(0)
    steps = [torch.randn(1, V) for _ in range(5)]
    assert -np.mean(step_max_logprobs(steps)) == pytest.approx(get_length_normalized_entropy(steps, [5]), rel=1e-12)


# ----- internal scores -----


def test_attn_eig_identity_attention_is_zero():
    attn = torch.eye(L).expand(1, 4, L, L)  # (batch, heads, L, L)
    assert get_attn_eig_prod([{0: attn}], layer_num=0, tok_lens=SPAN)[0] == pytest.approx(0.0, abs=1e-6)


def test_attn_eig_uniform_attention():
    attn = torch.full((1, 2, L, L), 0.25)
    assert get_attn_eig_prod([{0: attn}], layer_num=0, tok_lens=SPAN)[0] == pytest.approx(math.log(0.25), rel=1e-4)


def test_svd_score_increases_with_spread():
    torch.manual_seed(0)
    base = torch.randn(1, L, 16)
    small = get_svd_eval([{0: base * 0.01}], layer_num=0, tok_lens=SPAN)[0]
    large = get_svd_eval([{0: base * 10}], layer_num=0, tok_lens=SPAN)[0]
    assert np.isfinite(small) and np.isfinite(large)
    assert large > small


# ----- text scores -----


def test_ngram_scores():
    text = "a b c a b c"  # 3-grams: abc bca cab abc
    assert get_length_normalized_unique_ngrams(text, n=3) == pytest.approx(3 / 4)
    assert get_internal_ngram_overlap(text, n=3) == pytest.approx(1 / 4)


def test_ngram_scores_short_text():
    assert get_length_normalized_unique_ngrams("a b", n=3) == 1.0
    assert get_internal_ngram_overlap("a b", n=3) == 0.0


def test_length_statistics():
    assert get_length_statistics([2, 4]) == (3.0, 1.0)
    assert get_length_statistics([]) == (0.0, 0.0)


# ----- semantic entropy -----


class PrefixEntailment:
    """Two texts entail each other iff their first word matches."""

    def check_implication(self, a, b, *args, **kwargs):
        return 2 if a.split()[0] == b.split()[0] else 1


def test_semantic_ids_groups_equivalent_answers():
    answers = ["Paris is it", "Paris yes", "London maybe", "Paris"]
    assert get_semantic_ids(answers, PrefixEntailment(), strict_entailment=True) == [0, 0, 1, 0]


def test_cluster_assignment_entropy():
    assert cluster_assignment_entropy([0, 0, 0]) == pytest.approx(0.0)
    assert cluster_assignment_entropy([0, 1]) == pytest.approx(math.log(2))


def test_semantic_entropy_single_cluster_is_zero():
    log_lik = logsumexp_by_id([0, 0, 0], [-1.0, -2.0, -3.0])
    assert predictive_entropy_rao(np.array(log_lik)) == pytest.approx(0.0, abs=1e-9)


def test_semantic_entropy_equal_clusters_is_log_k():
    log_lik = logsumexp_by_id([0, 1, 2], [-1.0, -1.0, -1.0])
    assert predictive_entropy_rao(np.array(log_lik)) == pytest.approx(math.log(3))
