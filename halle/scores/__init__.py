"""Hallucination-detection scores, grouped by the signal they use."""

from halle.scores.logit_scores import (
    perplexity,
    logit_entropy,
    window_logit_entropy,
    probability_margin,
    get_lenghthNormalized_entropy,
    step_max_logprobs,
)
from halle.scores.internal_scores import (
    centered_svd_val,
    get_svd_eval,
    get_attn_eig_prod,
)
from halle.scores.self_eval import (
    calculate_p_true,
)
from halle.scores.text_scores import (
    get_length_statistics,
    get_length_normalized_unique_ngrams,
    get_internal_ngram_overlap,
)
from halle.scores.semantic_entropy import (
    get_semantic_ids,
    logsumexp_by_id,
    predictive_entropy_rao,
    cluster_assignment_entropy,
)
from halle.scores.reference_scores import (
    calculate_bertscore,
)
from halle.scores.registry import (
    ANSWER,
    FORWARD,
    METRICS,
    MODEL,
    SAMPLES,
    AnswerContext,
    Metric,
    compute_metrics,
    get_metrics,
    register_metric,
    required_inputs,
)
