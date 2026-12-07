# HALL-E

Builds a hallucination-detection feature dataset: for each question it generates an answer with an
instruction-tuned LLM and records uncertainty / internal-state scores that can later be used to train or
evaluate a hallucination detector.

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended. Gated models (Llama, Gemma) require accepting their licence on
Hugging Face and logging in: `huggingface-cli login` (or `hf auth login`).

## Usage

Run from the repository root:

```bash
# Default: 3 models x 3 datasets, 5 questions each, 5 sampled answers per question
python -m halle.pipeline

# Custom run
python -m halle.pipeline \
    --models Qwen/Qwen3-4B-Instruct-2507 \
    --datasets svamp nq_open \
    --num-samples 200 \
    --num-generations 5 \
    --output dataset/qwen_run.jsonl
```

| Option | Default | Description |
| --- | --- | --- |
| `--models` | Qwen3-4B, Llama-3.2-3B, Gemma-3-1B | Hugging Face model IDs (Llama, Qwen, Mistral and Gemma families) |
| `--datasets` | `truthful_qa nq_open svamp` | Datasets to process |
| `--num-samples` | `5` | Questions per dataset (`0` = all) |
| `--num-generations` | `5` | Sampled answers used for semantic entropy |
| `--max-new-tokens` | `256` | Generation length limit |
| `--layer` | `15` | Layer used for `svd_score` and `attn_eig` |
| `--quantization` | none | `4bit` or `8bit` (needs `bitsandbytes`) |
| `--metrics` | all | Metrics to compute, e.g. `--metrics perplexity p_true` |
| `--list-metrics` | | Print available metrics and exit |
| `--output` | `dataset/hallucination_dataset.jsonl` | Output file (appended to) |
| `--no-resume` | off | By default, samples already in the output file for the same model+dataset are skipped |

## Output format

One JSON object per line:

```json
{
  "model": "Qwen/Qwen3-4B-Instruct-2507",
  "dataset": "svamp",
  "question": "...",
  "response": "greedy answer",
  "sampled_responses": ["...", "..."],
  "semantic_ids": [0, 0, 1, 0, 0],
  "ground_truth": ["..."],
  "metrics": {
    "perplexity": 1.4, "logit_entropy": 0.3, "window_entropy": 1.1, "prob_margin": 0.8,
    "length_norm_entropy": 0.1, "ln_norm_unique_ngrams": 0.97, "ngram_overlap": 0.0,
    "svd_score": 5.2, "attn_eig": -2.1, "p_true": 0.93, "avg_length": 87,
    "semantic_entropy": 0.5, "cluster_entropy": 0.5
  }
}
```

## Metrics

| Metric | Source |
| --- | --- |
| `perplexity`, `logit_entropy`, `window_entropy`, `prob_margin`, `length_norm_entropy` | Token probabilities of the greedy answer |
| `svd_score` | Eigen-score of hidden states at `--layer` |
| `attn_eig` | Mean log-diagonal of attention maps at `--layer` |
| `p_true` | Model's own probability that its answer is true |
| `ln_norm_unique_ngrams`, `ngram_overlap`, `avg_length` | Surface statistics of the answer |
| `semantic_entropy`, `cluster_entropy` | Agreement between sampled answers, clustered with DeBERTa-MNLI |

Only the inputs the selected metrics need are computed: without any `forward` metric the extra forward
pass is skipped, and the DeBERTa entailment model is only loaded if a `samples` metric is selected.

Correctness labels are **not** computed here (BERTScore was removed from the features to avoid leaking the
ground truth); label the `response` against `ground_truth` in a separate step.
`halle.scores.calculate_bertscore` is still available for that.

## Project layout

```
halle/
  pipeline.py            # CLI + generation loop (generate -> forward pass -> sample -> metrics -> JSONL)
  models/                # LLM wrapper (hf_models.py) and NLI model for semantic clustering
  scores/
    registry.py          # AnswerContext, @register_metric, compute_metrics
    metrics.py           # registered metrics (adapters from AnswerContext to score functions)
    logit_scores.py      # pure score functions, grouped by signal ...
    internal_scores.py
    self_eval.py
    text_scores.py
    semantic_entropy.py
    reference_scores.py  # uses ground truth -> not a detector feature
  utils/utils.py
tests/
```

## Adding a metric

Write the score function in the matching `halle/scores/*_scores.py` file, then register it in
`halle/scores/metrics.py`:

```python
@register_metric("max_token_prob", requires={FORWARD})
def _max_token_prob(ctx):
    """Mean max probability of the answer tokens."""
    i1, i2 = ctx.tok_lens[0]
    return ctx.logits[i1 - 1:i2 - 1].softmax(-1).max(-1).values.mean().item()
```

`requires` tells the pipeline what the metric needs; it is skipped for samples where that is missing:

| Requirement | Gives the metric |
| --- | --- |
| `ANSWER` | non-empty greedy answer: `answer`, `answer_token_ids`, `gen_scores` |
| `FORWARD` | `logits`, `hidden_states[layer_num]`, `attentions[layer_num]` (implies `ANSWER`) |
| `SAMPLES` | `sampled_responses`, `sampled_log_likelihoods`, `semantic_ids` |

`ctx.model`, `ctx.tokenizer` and `ctx.device` are always available. Add a unit test in `tests/test_scores.py`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                    # all tests
pytest -m "not integration"   # skip tests that download a tiny model from the Hub
```
