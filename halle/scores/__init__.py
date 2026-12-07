"""Hallucination-detection scores, grouped by the signal they use."""

from halle.scores.internal_scores import (
    centered_svd_val,
    get_attn_eig_prod,
    get_svd_eval,
)
from halle.scores.logit_scores import (
    get_length_normalized_entropy,
    logit_entropy,
    perplexity,
    probability_margin,
    step_max_logprobs,
    window_logit_entropy,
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
from halle.scores.self_eval import (
    calculate_p_true,
)
from halle.scores.semantic_entropy import (
    cluster_assignment_entropy,
    get_semantic_ids,
    logsumexp_by_id,
    predictive_entropy_rao,
)
from halle.scores.text_scores import (
    get_internal_ngram_overlap,
    get_length_normalized_unique_ngrams,
    get_length_statistics,
)
