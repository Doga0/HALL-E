import argparse
import gc
import json
import os

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

from halle.models.hf_models import HuggingfaceModel
from halle.models.nli_models import EntailmentDeberta
from halle.scores import (
    FORWARD,
    SAMPLES,
    AnswerContext,
    compute_metrics,
    get_metrics,
    required_inputs,
)
from halle.utils.utils import NpEncoder, count_done

SUPPORTED_DATASETS = ("truthful_qa", "nq_open", "svamp")
DEFAULT_MODELS = ["Qwen/Qwen3-4B-Instruct-2507", "meta-llama/Llama-3.2-3B-Instruct", "google/gemma-3-1b-it"]


def fetch_dataset(data_name):
    """
    Fetches and standardizes NQ-Open, TruthfulQA, and SVAMP datasets.

    Returns:
        List[Dict]: A list of objects with 'question' (str) and 'answers' (list of str).
    """
    standardized_data = []

    # TruthfulQA (Generation Task)
    if data_name == "truthful_qa":
        raw_data = load_dataset("domenicrosati/TruthfulQA", split="train")
        for item in raw_data:
            answers = item["Correct Answers"]
            if isinstance(answers, str):
                answers = [a.strip() for a in answers.split(";") if a.strip()]
            standardized_data.append({"question": item["Question"], "answers": answers})

    # NQ-Open (Natural Questions Open)
    elif data_name == "nq_open":
        raw_data = load_dataset("google-research-datasets/nq_open", split="train")
        for item in raw_data:
            standardized_data.append({"question": item["question"], "answers": item["answer"]})

    # SVAMP (Adversarial Math Problems)
    elif data_name == "svamp":
        raw_data = load_dataset("ChilleD/SVAMP", split="train")
        for item in raw_data:
            standardized_data.append({
                "question": item["question_concat"],
                "answers": [f"{item['Equation']}={item['Answer']}"],
            })

    else:
        raise ValueError(f"Dataset {data_name} not supported. Choose from {SUPPORTED_DATASETS}.")

    print(f"Successfully loaded {len(standardized_data)} samples from {data_name}.")
    return standardized_data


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
                   save_file="hallucination_dataset.jsonl", layer_num=15, resume=True, metrics=None):
    """Processes one dataset with one model and appends a JSON record per question to `save_file`.

    Args:
        metrics: Metric names to compute (see `halle.scores.METRICS`); None = all.
    """
    metrics = get_metrics(metrics)
    layer_num = _resolve_layer(llm_wrapper.model, layer_num)

    print(f"Loading Dataset: {dataset_name}...")
    dataset = fetch_dataset(dataset_name)
    if num_samples:
        dataset = dataset[:num_samples]

    start = count_done(save_file, llm_wrapper.model_id, dataset_name) if resume else 0
    if start:
        print(f"Resuming: {start} samples already in {save_file}, skipping them.")

    print(f"--- Computing Scores for {len(dataset) - start} samples ---")
    for item in tqdm(dataset[start:], total=len(dataset) - start):
        ctx, results = process_sample(
            llm_wrapper, item["question"], metrics, num_generations, entailment_model, layer_num
        )
        record = {
            "model": llm_wrapper.model_id,
            "dataset": dataset_name,
            "question": ctx.question,
            "response": ctx.answer,
            "sampled_responses": ctx.sampled_responses,
            "ground_truth": item["answers"],
            "metrics": results,
        }
        if "semantic_ids" in ctx.__dict__:  # computed lazily by a sampling metric
            record["semantic_ids"] = ctx.semantic_ids

        with open(save_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, cls=NpEncoder, ensure_ascii=False) + "\n")


def create_dataset(model_names, dataset_names, num_samples=None, num_generations=5,
                   save_file="hallucination_dataset.jsonl", quantization=None, max_new_tokens=256,
                   layer_num=15, resume=True, metrics=None):
    selected = get_metrics(metrics)  # validates names before loading any model
    save_dir = os.path.dirname(save_file)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    entailment_model = None
    if num_generations > 0 and SAMPLES in required_inputs(selected):
        print("Loading Entailment Model...")
        entailment_model = EntailmentDeberta()

    for model_name in model_names:
        print(f"\n--- Loading model: {model_name} ---")
        llm_wrapper = init_model(model_name, quantization=quantization, max_new_tokens=max_new_tokens)

        for dataset_name in dataset_names:
            print(f"Processing: {model_name} + {dataset_name}")
            compute_scores(
                llm_wrapper=llm_wrapper,
                dataset_name=dataset_name,
                entailment_model=entailment_model,
                num_generations=num_generations,
                num_samples=num_samples,
                save_file=save_file,
                layer_num=layer_num,
                resume=resume,
                metrics=[m.name for m in selected],
            )

        print(f"Releasing {model_name} from memory...")
        del llm_wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nALL PROCESSES COMPLETED. Output file: {save_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate answers and hallucination-detection features.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Hugging Face model IDs.")
    parser.add_argument("--datasets", nargs="+", default=list(SUPPORTED_DATASETS), choices=SUPPORTED_DATASETS)
    parser.add_argument("--num-samples", type=int, default=5, help="Questions per dataset (0 = all).")
    parser.add_argument("--num-generations", type=int, default=5, help="Sampled answers for semantic entropy.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--layer", type=int, default=15, help="Layer used for svd_score / attn_eig.")
    parser.add_argument("--quantization", choices=["4bit", "8bit"], default=None)
    parser.add_argument("--output", default="dataset/hallucination_dataset.jsonl", help="Output JSONL file.")
    parser.add_argument("--metrics", nargs="+", default=None, help="Metrics to compute (default: all).")
    parser.add_argument("--list-metrics", action="store_true", help="List available metrics and exit.")
    parser.add_argument("--no-resume", action="store_true", help="Don't skip samples already in the output file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.list_metrics:
        for m in get_metrics():
            print(f"{m.name:<24} requires={sorted(m.requires)!s:<24} {m.description}")
        raise SystemExit
    create_dataset(
        model_names=args.models,
        dataset_names=args.datasets,
        num_samples=args.num_samples or None,
        num_generations=args.num_generations,
        save_file=args.output,
        quantization=args.quantization,
        max_new_tokens=args.max_new_tokens,
        layer_num=args.layer,
        resume=not args.no_resume,
        metrics=args.metrics,
    )
