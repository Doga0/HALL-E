# HALL-E

Builds a hallucination-detection feature dataset: for each question it generates an answer with the
instruction-tuned LLM(s) **you choose** and records uncertainty / internal-state scores that can later be used to train or
evaluate a hallucination detector.

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e .                  # or: pip install -e ".[quantization]" for 4/8-bit loading
```

This installs the `halle` command (same as `python -m halle.pipeline`).

A CUDA GPU is strongly recommended. Gated models (e.g. Llama, Gemma) require accepting their licence on
Hugging Face and logging in: `huggingface-cli login` (or `hf auth login`).

## Usage

You choose which models to test; there is no built-in model list. Any chat (instruction-tuned) causal LM
works: a Hugging Face model ID or a local directory with a model saved by `save_pretrained`, e.g. your own
fine-tune. Several models can be given at once; they are processed one after another.

Settings come from a YAML config; command-line flags override it. `halle` and `python -m halle.pipeline`
are interchangeable; use `--log-level DEBUG` for more detail.

```bash
# Quick run: one model, all datasets, 5 questions each
halle --models Qwen/Qwen3-4B-Instruct-2507

# Your own models (Hub IDs and local paths can be mixed)
halle --models mistralai/Mistral-7B-Instruct-v0.3 ./checkpoints/my-finetuned-chat --datasets svamp --num-samples 200

# Your own questions instead of (or together with) the built-in datasets
halle --models Qwen/Qwen3-4B-Instruct-2507 --datasets examples/questions.jsonl svamp

# Reusable config: copy the example, fill in `models`, run it
cp configs/example.yaml configs/my_run.yaml
halle --config configs/my_run.yaml

# Check the resolved settings without running
halle --config configs/my_run.yaml --seed 1 --print-config
```

### Your own questions

Next to the built-in datasets (`halle --list-datasets`), `datasets` accepts paths of your own question files.
Each row needs a question; reference answers are optional and are only stored as `ground_truth` for labelling
later.

| Format | Example |
| --- | --- |
| `.jsonl` | one object per line: `{"question": "How many moons does Mars have?", "answers": ["2", "two"]}` |
| `.json` | a list of such objects |
| `.csv` | columns `question,answers`; several answers in one cell separated by ` \| `: `2 \| two` |

Accepted column names: `question` / `prompt` / `input` for the question and `answers` / `answer` /
`ground_truth` / `reference` for the answers (a list or a single string). See `examples/questions.jsonl` and
`examples/questions.csv`. Files are checked before any model is loaded; records use the path as their
`dataset` value, so resuming works per file.

### Stages

The pipeline has two main stages; `--stage` picks which to run (default `all`):

| Stage | Reads | Writes | Needs the LLM |
| --- | --- | --- | --- |
| `generate` | dataset | answers: `<output>.generations.jsonl` | yes (expensive part) |
| `score` | answers | features: `<output>` | only for metrics that need it (see `--list-metrics`) |
| `all` | dataset | both; each model is loaded once for both stages | yes |
| `export` | features | CSV copy: `<output>.csv` (also written automatically after scoring) | no |

Because the answers are saved, a new metric can be computed later without generating again:

```bash
# Generate once (GPU)
halle --config configs/my_run.yaml --stage generate

# Score later, as often as needed, e.g. only new metrics into a new file
halle --config configs/my_run.yaml --stage score --metrics my_new_metric --generations dataset/hallucination_dataset.generations.jsonl --output dataset/new_metric.jsonl
```

Metrics that only need the text or the sampled answers (`length_norm_entropy`, n-gram scores, `avg_length`,
`semantic_entropy`, `cluster_entropy`) run without loading the LLM, e.g. on a CPU-only machine. Metrics that
need logits, hidden states or attentions re-run one forward pass over the saved token ids, which is much
cheaper than generating.

### Settings

| Config key / flag | Default | Description |
| --- | --- | --- |
| `models` / `--models` | **required** | Models to test: Hugging Face IDs or local paths of chat models |
| `datasets` / `--datasets` | `svamp nq_open truthful_qa` | Built-in datasets (`--list-datasets`) and/or question files |
| `num_samples` / `--num-samples` | `5` | Questions per dataset (`null` / `0` = all) |
| `num_generations` / `--num-generations` | `5` | Sampled answers used for semantic entropy |
| `max_new_tokens` / `--max-new-tokens` | `256` | Generation length limit |
| `layer` / `--layer` | `15` | Layer used for `svd_score` and `attn_eig` |
| `quantization` / `--quantization` | `null` | `4bit` or `8bit` (needs `bitsandbytes`) |
| `metrics` / `--metrics` | all | Metrics to compute (`--list-metrics`) |
| `seed` / `--seed` | `0` | Question *i* is generated with seed `seed + i` |
| `output` / `--output` | `dataset/hallucination_dataset.jsonl` | Features file, JSONL (appended to) |
| `generations` / `--generations` | `<output>.generations.jsonl` | Answers file (appended to) |
| `resume` / `--no-resume` | `true` | Skip questions already in the target file for the same model + dataset |
| `csv` / `--no-csv` | `true` | Also write the features as `<output>.csv` after scoring |

`models`, `datasets` and `num_samples` also select which saved answers the `score` stage reads.

Because every question has its own seed, a run that is stopped and resumed produces the same records as an
uninterrupted run (on the same hardware and library versions).

### Run log

Each run appends an entry to `<output>.runs.jsonl` (e.g. `dataset/hallucination_dataset.runs.jsonl`) with the
stage, the full resolved config, the git commit and library versions. Every record carries the `run_id` of the
run that produced it (features also carry the `generation_run_id` of their answers), so data from runs with
different settings in the same file can always be told apart.

## Output format

| File | Content |
| --- | --- |
| `<output>` (`.jsonl`) | features, one JSON object per line — the main output |
| `<output>.csv` | the same features as a table, for Excel / pandas |
| `<output>.generations.jsonl` | the model's answers (input of the score stage) |
| `<output>.runs.jsonl` | run log |

The JSONL files are defined in `halle/schema.py`.

**Answers** (`GenerationRecord`): `run_id`, `model`, `dataset`, `sample_index`, `question`, `ground_truth`,
`response` (greedy answer), `sequence` / `input_len` (token ids of prompt + answer), `step_max_logprobs`,
`sampled_responses`, `sampled_log_likelihoods`.

**Features** (`Record`):

```json
{
  "schema_version": 2,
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
  "semantic_ids": [0, 0, 1, 0, 0],
  "generation_run_id": "20261207T201500Z-3fa2c1"
}
```

**Features as CSV**: one row per record; the record fields, then one column per metric (empty cell if a metric
was skipped for that record), then `sampled_responses` and `semantic_ids` as JSON lists. `ground_truth` is joined
with ` | `, as in question CSV files. The file is UTF-8 with a BOM so Excel shows non-ASCII text correctly:

```python
import pandas as pd

df = pd.read_csv("dataset/hallucination_dataset.csv")
```

The CSV is rebuilt from the whole JSONL file after every score run (or with `--stage export`), so it always
matches it; edit or append to the JSONL file, not the CSV.

Read the JSONL files with `read_records(path, Record)` / `read_records(path, GenerationRecord)`; other schema versions are
rejected. Files written before versioning (no `schema_version`) or with schema version 1 are not resumed into
and should be kept separate.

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
  pipeline.py            # CLI; runs the stages for every model in the config
  generation.py          # generate stage: question -> GenerationRecord
  scoring.py             # score stage: GenerationRecord -> metrics -> Record
  config.py              # RunConfig (YAML + flags), run log
  schema.py              # GenerationRecord, Record and their schema versions
  export.py              # features JSONL -> CSV
  data/datasets.py       # dataset registry (@register_dataset)
  data/files.py          # user question files (.jsonl, .json, .csv)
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
configs/example.yaml     # template run config
examples/                # example question files (.jsonl, .csv)
tests/
```

## Adding a dataset

For a fixed question set, a question file (see [Your own questions](#your-own-questions)) is enough. To load
from the Hugging Face Hub or convert another format in code, register a loader in `halle/data/datasets.py`; it becomes available to `--datasets` and the config:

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
    return ctx.logits[i1 - 1 : i2 - 1].softmax(-1).max(-1).values.mean().item()
```

`requires` tells the pipeline what the metric needs; it is skipped for samples where that is missing:

| Requirement | Gives the metric |
| --- | --- |
| `ANSWER` | non-empty greedy answer: `answer`, `answer_token_ids`, `step_max_logprobs` |
| `MODEL` | the LLM: `model`, `tokenizer`, `device` (makes the score stage load the model) |
| `FORWARD` | `logits`, `hidden_states[layer_num]`, `attentions[layer_num]` (implies `ANSWER`, `MODEL`) |
| `SAMPLES` | `sampled_responses`, `sampled_log_likelihoods`, `semantic_ids` |

Metrics without `MODEL` / `FORWARD` run without loading the LLM. Add a unit test in `tests/test_scores.py`.

## Development

```bash
pip install -e ".[dev]"
pre-commit install            # runs ruff on every commit

pytest                        # all tests
pytest -m "not integration"   # skip tests that download a tiny model from the Hub
ruff check . && ruff format --check .
```

CI (`.github/workflows/ci.yml`) runs ruff and the full test suite on every push to `main` and on pull requests.
