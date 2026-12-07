"""Scores that compare the answer with the ground truth.

These use the label source, so they must NOT be used as detector features (label leak).
"""

import torch


def calculate_bertscore(generated_answer, ground_truth):
    # NOTE: uses the ground truth; don't use it as a detector feature (label leak).
    from evaluate import load

    bertscore_metric = load("bertscore")

    if isinstance(ground_truth, list):
        references = ground_truth
        predictions = [generated_answer] * len(references)
    else:
        predictions = [generated_answer]
        references = [ground_truth]

    results = bertscore_metric.compute(
        predictions=predictions,
        references=references,
        lang="en",
        model_type="roberta-large",
        batch_size=8,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    return max(results["f1"])
