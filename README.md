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

Run from the repository root. Settings come from a YAML config; command-line flags override it.

```bash
# Default: 3 models x 3 datasets, 5 questions each, 5 sampled answers per question
python -m halle.pipeline --config configs/default.yaml

# Override some settings
python -m halle.pipeline --config configs/default.yaml     --models Qwen/Qwen3-4B-Instruct-2507 --datasets svamp --num-samples 200     --output dataset/qwen_svamp.jsonl

# Check the resolved settings without running
python -m halle.pipeline --config configs/default.yaml --seed 1 --print-config
```

| Config key / flag | Default | Description |
| --- | --- | --- |
| `models` / `--models` | Qwen3-4B, Llama-3.2-3B, Gemma-3-1B | Hugging Face model IDs (any chat model) |
| `datasets` / `--datasets` | `svamp nq_open truthful_qa` | Datasets (`--list-datasets`) |
| `num_samples` / `--num-samples` | `5` | Questions per dataset (`null` / `0` = all) |
| `num_generations` / `--num-generations` | `5` | Sampled answers used for semantic entropy |
| `max_new_tokens` / `--max-new-tokens` | `256` | Generation length limit |
| `layer` / `--layer` | `15` | Layer used for `svd_score` and `attn_eig` |
| `quantization` / `--quantization` | `null` | `4bit` or `8bit` (needs `bitsandbytes`) |
| `metrics` / `--metrics` | all | Metrics to compute (`--list-metrics`) |
| `seed` / `--seed` | `0` | Question *i* is generated with seed `seed + i` |
| `output` / `--output` | `dataset/hallucination_dataset.jsonl` | Output file (appended to) |
| `resume` / `--no-resume` | `true` | Skip questions already in the output file for the same model + dataset |

Because every question has its own seed, a run that is stopped and resumed produces the same records as an
uninterrupted run (on the same hardware and library versions).

### Run log

Each run appends an entry to `<output>.runs.jsonl` (e.g. `dataset/hallucination_dataset.runs.jsonl`) with the
full resolved config, the git commit and library versions. Every record carries the `run_id` of the run that
produced it, so data from runs with different settings in the same file can always be told apart.

## Output format

One JSON object per line, defined by `halle.schema.Record`:

```json
{
  "schema_version": 1,
  "run_id": "20261207T201500Z-3fa2c1",
  "model": "Qwen/Qwen3-4B-Instruct-2507",
  "dataset": "svamp",
  "sample_index": 0,
  "question": "...",
  "response": "greedy answer",
  "ground_truth": ["..."],
  "metrics": {
    "perplexity": 1.4, "logit_entropy": 0.3, "window_entropy": 1.1, "prob_margin": 0.8,
    "length_norm_entropy": 0.1, "ln_norm_unique_ngrams": 0.97, "ngram_overlap": 0.0,
    "svd_score": 5.2, "attn_eig": -2.1, "p_true": 0.93, "avg_length": 87,
    "semantic_entropy": 0.5, "cluster_entropy": 0.5
  },
  "sampled_responses": ["...", "..."],
  "semantic_ids": [0, 0, 1, 0, 0]
}
```

Read records with `Record.from_json(line)`; it rejects other schema versions. Files written before
versioning (no `schema_version`) are not resumed into and should be kept separate.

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
  config.py              # RunConfig (YAML + flags), run log
  schema.py              # output Record + SCHEMA_VERSION
  data/datasets.py       # dataset registry (@register_dataset)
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
configs/default.yaml
tests/
```

## Adding a dataset

Register a loader in `halle/data/datasets.py`; it becomes available to `--datasets` and the config:

```python
@register_dataset("my_dataset")
def load_my_dataset():
    """One-line description shown by --list-datasets."""
    return [{"question": x["q"], "answers": [x["a"]]} for x in _hf("org/name", split="train")]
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
