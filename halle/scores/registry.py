"""Metric registry.

A metric is a function ``fn(ctx: AnswerContext) -> float`` registered with :func:`register_metric`.
The score stage runs every selected metric on each generated answer and only loads / computes the
expensive inputs (the LLM, its forward pass, the entailment model) that the selected metrics require.

Adding a metric::

    @register_metric("my_metric", requires={ANSWER, FORWARD})
    def my_metric(ctx):
        return float(ctx.logits.mean())
"""

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence

import numpy as np
import torch

# Requirements a metric can declare.
ANSWER = "answer"  # The greedy answer has at least one token.
MODEL = "model"  # The LLM itself (ctx.model / ctx.tokenizer), e.g. to ask it questions.
FORWARD = "forward"  # Logits / hidden states / attentions of [prompt + answer] (implies ANSWER, MODEL).
SAMPLES = "samples"  # Sampled answers, their log-likelihoods and an entailment model.

ALL_REQUIREMENTS = frozenset({ANSWER, MODEL, FORWARD, SAMPLES})


@dataclass
class AnswerContext:
    """Everything a metric may need about one generated answer."""

    question: str
    answer: str
    answer_token_ids: torch.Tensor  # (n_answer_tokens,)
    sequence: torch.Tensor  # (input_len + n_answer_tokens,) prompt + answer token ids, on CPU
    input_len: int
    step_max_logprobs: Sequence[float]  # log max-probability of each greedy generation step
    model: Any = None
    tokenizer: Any = None
    device: Any = None
    layer_num: int = 15

    # Filled when a selected metric requires FORWARD.
    logits: Optional[torch.Tensor] = None  # (seq_len, vocab), float, CPU
    hidden_states: Dict[int, torch.Tensor] = field(default_factory=dict)  # layer -> (1, seq_len, hidden)
    attentions: Dict[int, torch.Tensor] = field(default_factory=dict)  # layer -> (1, heads, seq, seq)

    # Filled when a selected metric requires SAMPLES.
    sampled_responses: List[str] = field(default_factory=list)
    sampled_log_likelihoods: List[float] = field(default_factory=list)  # length-normalized
    entailment_model: Any = None

    @property
    def n_answer_tokens(self) -> int:
        return len(self.answer_token_ids)

    @property
    def tok_lens(self):
        """[(start, end)] span of the answer in `sequence`, in the format the score functions expect."""
        return [(self.input_len, len(self.sequence))]

    @cached_property
    def semantic_ids(self) -> List[int]:
        from halle.scores.semantic_entropy import get_semantic_ids

        return get_semantic_ids(self.sampled_responses, self.entailment_model, strict_entailment=True)

    def has(self, requirement: str) -> bool:
        if requirement == ANSWER:
            return self.n_answer_tokens > 0
        if requirement == MODEL:
            return self.model is not None
        if requirement == FORWARD:
            return self.logits is not None
        if requirement == SAMPLES:
            return len(self.sampled_responses) > 0 and self.entailment_model is not None
        raise ValueError(f"Unknown requirement `{requirement}`.")


@dataclass(frozen=True)
class Metric:
    name: str
    fn: Callable[[AnswerContext], float]
    requires: FrozenSet[str]
    description: str = ""

    def available(self, ctx: AnswerContext) -> bool:
        return all(ctx.has(r) for r in self.requires)

    def __call__(self, ctx: AnswerContext) -> float:
        return self.fn(ctx)


METRICS: Dict[str, Metric] = {}


def register_metric(name: str, requires: Iterable[str] = (), description: str = ""):
    requires = frozenset(requires)
    unknown = requires - ALL_REQUIREMENTS
    if unknown:
        raise ValueError(f"Unknown requirements {sorted(unknown)} for metric `{name}`.")
    if FORWARD in requires:
        requires = requires | {ANSWER, MODEL}

    def decorator(fn):
        if name in METRICS:
            raise ValueError(f"Metric `{name}` is already registered.")
        METRICS[name] = Metric(name, fn, requires, description or (fn.__doc__ or "").strip())
        return fn

    return decorator


def get_metrics(names: Optional[Iterable[str]] = None) -> List[Metric]:
    """Returns the requested metrics in registration order (all metrics if `names` is None)."""
    # Importing the definitions module populates METRICS.
    import halle.scores.metrics  # noqa: F401

    if names is None:
        return list(METRICS.values())
    names = list(names)
    unknown = [n for n in names if n not in METRICS]
    if unknown:
        raise ValueError(f"Unknown metrics {unknown}. Available: {list(METRICS)}")
    return [m for m in METRICS.values() if m.name in names]


def required_inputs(metrics: Iterable[Metric]) -> FrozenSet[str]:
    return frozenset().union(*(m.requires for m in metrics))


def compute_metrics(metrics: Iterable[Metric], ctx: AnswerContext) -> Dict[str, float]:
    """Runs every metric whose requirements are met by `ctx`; others are skipped."""
    results = {}
    for metric in metrics:
        if metric.available(ctx):
            value = metric(ctx)
            results[metric.name] = value.item() if isinstance(value, np.generic) else value
    return results
