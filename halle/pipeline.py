import argparse
import gc
import os

import numpy as np
import torch
from tqdm import tqdm
from transformers import set_seed

from halle.config import RunConfig, log_run, new_run_id
from halle.data import DATASETS, fetch_dataset
from halle.models.hf_models import HuggingfaceModel
from halle.models.nli_models import EntailmentDeberta
from halle.schema import Record
from halle.scores import (
    FORWARD,
    SAMPLES,
    AnswerContext,
    compute_metrics,
    get_metrics,
    required_inputs,
)
from halle.utils.utils import completed_indices


def init_model(model_name, quantization=None, max_new_tokens=256):
    return HuggingfaceModel(model_name, quantization=quantization, max_new_tokens=max_new_tokens)


def _resolve_layer(model, layer_num):
    num_layers = model.config.get_text_config().num_hidden_layers
    if layer_num >= num_layers:
        print(f"layer_num={layer_num} >= model depth ({num_layers}); using middle layer {num_layers // 2}.")
        return num_layers // 2
    return layer_num


def generate_greedy(llm_wrapper, question):
    """Generates the main (greedy) answer and returns an AnswerContext without forward/sample data."""
    tokenizer = llm_wrapper.tokenizer
    inputs = llm_wrapper.encode(llm_wrapper.apply_template(question))
    input_len = inputs.input_ids.shape[1]

    with torch.no_grad():
        gen_out = llm_wrapper.model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            return_dict_in_generate=True,
            output_scores=True,
            max_new_tokens=llm_wrapper.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )

    sequence = gen_out.sequences[0].cpu()
    answer_token_ids = sequence[input_len:]
    return AnswerContext(
        question=question,
        answer=tokenizer.decode(answer_token_ids, skip_special_tokens=True).strip(),
        answer_token_ids=answer_token_ids,
        sequence=sequence,
        input_len=input_len,
        gen_scores=[s.cpu() for s in gen_out.scores],
        model=llm_wrapper.model,
        tokenizer=tokenizer,
        device=llm_wrapper.device,
    )


def run_forward(llm_wrapper, ctx, layer_num):
    """Single forward pass on [prompt + answer] to get aligned logits, hidden states and attentions."""
    with torch.no_grad():
        outputs = llm_wrapper.model(
            ctx.sequence.unsqueeze(0).to(llm_wrapper.device), output_hidden_states=True, output_attentions=True
        )
    ctx.layer_num = layer_num
    ctx.logits = outputs.logits[0].float().cpu()
    ctx.hidden_states = {layer_num: outputs.hidden_states[layer_num].float().cpu()}
    ctx.attentions = {layer_num: outputs.attentions[layer_num].float().cpu()}


def release_forward(ctx):
    ctx.logits = None
    ctx.hidden_states = {}
    ctx.attentions = {}


def sample_answers(llm_wrapper, ctx, num_generations, entailment_model):
    """Samples answers for consistency metrics (semantic entropy)."""
    for _ in range(num_generations):
        ans, log_lik = llm_wrapper.predict(ctx.question)
        ctx.sampled_responses.append(ans)
        ctx.sampled_log_likelihoods.append(np.mean(log_lik) if log_lik else 0.0)
    ctx.entailment_model = entailment_model


def process_sample(llm_wrapper, question, metrics, num_generations, entailment_model, layer_num):
    """Generates an answer for `question` and computes the selected metrics. Returns (ctx, metrics dict)."""
    needs = required_inputs(metrics)
    ctx = generate_greedy(llm_wrapper, question)
    ctx.layer_num = layer_num

    # Metrics on the greedy answer first, so the forward-pass tensors can be freed before sampling.
    answer_metrics = [m for m in metrics if SAMPLES not in m.requires]
    sample_metrics = [m for m in metrics if SAMPLES in m.requires]

    if FORWARD in needs and ctx.n_answer_tokens > 0:
        run_forward(llm_wrapper, ctx, layer_num)
    results = compute_metrics(answer_metrics, ctx)
    release_forward(ctx)

    if num_generations > 0:
        sample_answers(llm_wrapper, ctx, num_generations, entailment_model)
    results.update(compute_metrics(sample_metrics, ctx))

    return ctx, results


def compute_scores(llm_wrapper, dataset_name, entailment_model, num_generations=5, num_samples=None,
                   save_file="hallucination_dataset.jsonl", layer_num=15, resume=True, metrics=None,
                   seed=0, run_id="adhoc"):
    """Processes one dataset with one model and appends a Record per question to `save_file`.

    Args:
        metrics: Metric names to compute (see `halle.scores.METRICS`); None = all.
        seed: Sample i is generated with seed `seed + i`, so results don't depend on resuming.
    """
    metrics = get_metrics(metrics)
    layer_num = _resolve_layer(llm_wrapper.model, layer_num)

    print(f"Loading Dataset: {dataset_name}...")
    dataset = fetch_dataset(dataset_name)
    if num_samples:
        dataset = dataset[:num_samples]

    done = completed_indices(save_file, llm_wrapper.model_id, dataset_name) if resume else set()
    todo = [i for i in range(len(dataset)) if i not in done]
    if done:
        print(f"Resuming: {len(dataset) - len(todo)} samples already in {save_file}, skipping them.")

    print(f"--- Computing Scores for {len(todo)} samples ---")
    for idx in tqdm(todo):
        item = dataset[idx]
        set_seed(seed + idx)
        ctx, results = process_sample(
            llm_wrapper, item["question"], metrics, num_generations, entailment_model, layer_num
        )
        record = Record(
            run_id=run_id,
            model=llm_wrapper.model_id,
            dataset=dataset_name,
            sample_index=idx,
            question=ctx.question,
            response=ctx.answer,
            ground_truth=item["answers"],
            metrics=results,
            sampled_responses=ctx.sampled_responses,
            # computed lazily, only if a sampling metric was selected
            semantic_ids=ctx.__dict__.get("semantic_ids"),
        )
        with open(save_file, "a", encoding="utf-8") as f:
            f.write(record.to_json() + "\n")


def create_dataset(config: RunConfig):
    """Runs every (model, dataset) pair of `config` and appends the records to `config.output`."""
    selected = get_metrics(config.metrics)  # validates names before loading any model
    unknown = [d for d in config.datasets if d not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown datasets {unknown}. Available: {list(DATASETS)}")

    save_dir = os.path.dirname(config.output)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    run_id = new_run_id()
    log_run(config, run_id)
    print(f"Run {run_id} (config logged to {config.runs_file})")

    entailment_model = None
    if config.num_generations > 0 and SAMPLES in required_inputs(selected):
        print("Loading Entailment Model...")
        entailment_model = EntailmentDeberta()

    for model_name in config.models:
        print(f"\n--- Loading model: {model_name} ---")
        llm_wrapper = init_model(model_name, quantization=config.quantization, max_new_tokens=config.max_new_tokens)

        for dataset_name in config.datasets:
            print(f"Processing: {model_name} + {dataset_name}")
            compute_scores(
                llm_wrapper=llm_wrapper,
                dataset_name=dataset_name,
                entailment_model=entailment_model,
                num_generations=config.num_generations,
                num_samples=config.num_samples,
                save_file=config.output,
                layer_num=config.layer,
                resume=config.resume,
                metrics=[m.name for m in selected],
                seed=config.seed,
                run_id=run_id,
            )

        print(f"Releasing {model_name} from memory...")
        del llm_wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nALL PROCESSES COMPLETED. Output file: {config.output}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate answers and hallucination-detection features.",
        epilog="Settings come from --config (if given); flags override them.",
    )
    parser.add_argument("--config", help="YAML config file (see configs/default.yaml).")
    # All overrides default to None so that only flags given explicitly override the config.
    parser.add_argument("--models", nargs="+", help="Hugging Face model IDs.")
    parser.add_argument("--datasets", nargs="+", help=f"Datasets: {', '.join(DATASETS)}.")
    parser.add_argument("--num-samples", type=int, help="Questions per dataset (0 = all).")
    parser.add_argument("--num-generations", type=int, help="Sampled answers for semantic entropy.")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--layer", type=int, help="Layer used for svd_score / attn_eig.")
    parser.add_argument("--quantization", choices=["4bit", "8bit"])
    parser.add_argument("--metrics", nargs="+", help="Metrics to compute (default: all).")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", help="Output JSONL file.")
    parser.add_argument("--no-resume", dest="resume", action="store_const", const=False,
                        help="Don't skip samples already in the output file.")
    parser.add_argument("--list-metrics", action="store_true", help="List available metrics and exit.")
    parser.add_argument("--list-datasets", action="store_true", help="List available datasets and exit.")
    parser.add_argument("--print-config", action="store_true", help="Print the resolved config and exit.")
    return parser.parse_args(argv)


def build_config(args) -> RunConfig:
    overrides = {
        k: getattr(args, k)
        for k in ("models", "datasets", "num_samples", "num_generations", "max_new_tokens", "layer",
                  "quantization", "metrics", "seed", "output", "resume")
    }
    if args.config:
        return RunConfig.from_yaml(args.config, **overrides)
    return RunConfig(**{k: v for k, v in overrides.items() if v is not None})


def main(argv=None):
    args = parse_args(argv)
    if args.list_metrics:
        for m in get_metrics():
            print(f"{m.name:<24} requires={sorted(m.requires)!s:<24} {m.description}")
        return
    if args.list_datasets:
        for name, loader in DATASETS.items():
            print(f"{name:<16} {(loader.__doc__ or '').strip()}")
        return
    config = build_config(args)
    if args.print_config:
        print(config.to_yaml(), end="")
        return
    create_dataset(config)


if __name__ == "__main__":
    main()
