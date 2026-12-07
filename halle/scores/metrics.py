"""Metric definitions: adapters from :class:`AnswerContext` to the score functions.

Registration order is the order metrics appear in the output.
"""

import numpy as np

from halle.scores.internal_scores import get_attn_eig_prod, get_svd_eval
from halle.scores.logit_scores import (
    get_lenghthNormalized_entropy,
    logit_entropy,
    perplexity,
    probability_margin,
    window_logit_entropy,
)
from halle.scores.registry import ANSWER, FORWARD, SAMPLES, register_metric
from halle.scores.self_eval import calculate_p_true
from halle.scores.semantic_entropy import cluster_assignment_entropy, logsumexp_by_id, predictive_entropy_rao
from halle.scores.text_scores import get_internal_ngram_overlap, get_length_normalized_unique_ngrams

# ----- token probabilities -----


@register_metric("perplexity", requires={FORWARD})
def _perplexity(ctx):
    """Perplexity of the answer tokens."""
    return perplexity([ctx.logits], [ctx.sequence.unsqueeze(0)], ctx.tok_lens)[0]


@register_metric("logit_entropy", requires={FORWARD})
def _logit_entropy(ctx):
    """Mean token-level entropy over the answer."""
    return logit_entropy([ctx.logits], ctx.tok_lens)[0]


@register_metric("window_entropy", requires={FORWARD})
def _window_entropy(ctx):
    """Max mean entropy over 3-token windows of the answer."""
    return window_logit_entropy([ctx.logits], ctx.tok_lens, w=3)[0]


@register_metric("prob_margin", requires={FORWARD})
def _prob_margin(ctx):
    """Mean gap between the top-2 token probabilities."""
    return probability_margin([ctx.logits], ctx.tok_lens)[0]


@register_metric("length_norm_entropy", requires={ANSWER})
def _length_norm_entropy(ctx):
    """Negative mean log max-probability of the generation steps."""
    return get_lenghthNormalized_entropy(ctx.gen_scores, [ctx.n_answer_tokens])


# ----- surface statistics -----


@register_metric("ln_norm_unique_ngrams", requires={ANSWER})
def _unique_ngrams(ctx):
    """Fraction of unique word 3-grams."""
    return get_length_normalized_unique_ngrams(ctx.answer, n=3)


@register_metric("ngram_overlap", requires={ANSWER})
def _ngram_overlap(ctx):
    """Fraction of repeated word 3-grams."""
    return get_internal_ngram_overlap(ctx.answer, n=3)


# ----- internal states -----


@register_metric("svd_score", requires={FORWARD})
def _svd_score(ctx):
    """Eigen-score of hidden states at `layer_num`."""
    return get_svd_eval([ctx.hidden_states], layer_num=ctx.layer_num, tok_lens=ctx.tok_lens)[0]


@register_metric("attn_eig", requires={FORWARD})
def _attn_eig(ctx):
    """Mean log-diagonal of attention maps at `layer_num`."""
    return get_attn_eig_prod([ctx.attentions], layer_num=ctx.layer_num, tok_lens=ctx.tok_lens)[0]


# ----- self-evaluation -----


@register_metric("p_true", requires={ANSWER})
def _p_true(ctx):
    """Model's own probability that its answer is true."""
    return calculate_p_true(ctx.model, ctx.tokenizer, ctx.question, ctx.answer, ctx.device)


@register_metric("avg_length", requires={ANSWER})
def _avg_length(ctx):
    """Number of answer tokens."""
    return ctx.n_answer_tokens


# ----- sampling consistency -----


@register_metric("semantic_entropy", requires={SAMPLES})
def _semantic_entropy(ctx):
    """Entropy over meaning clusters of the sampled answers, weighted by likelihood."""
    log_lik_per_id = logsumexp_by_id(ctx.semantic_ids, ctx.sampled_log_likelihoods, agg="sum_normalized")
    return predictive_entropy_rao(np.array(log_lik_per_id))


@register_metric("cluster_entropy", requires={SAMPLES})
def _cluster_entropy(ctx):
    """Entropy of cluster sizes of the sampled answers (ignores likelihoods)."""
    return cluster_assignment_entropy(ctx.semantic_ids)
