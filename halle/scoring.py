"""Score stage: metrics computed from GenerationRecords, saved as Records.

The LLM is only needed for metrics that require MODEL or FORWARD (one forward pass over the saved token
ids, much cheaper than generating). Text and sampling metrics run without it, e.g. on a CPU-only machine.
"""

import logging

import torch
from tqdm import tqdm

from halle.schema import Record
from halle.scores import FORWARD, SAMPLES, AnswerContext, compute_metrics, required_inputs
from halle.utils.utils import completed_indices

logger = logging.getLogger(__name__)


def resolve_layer(model, layer_num):
    num_layers = model.config.get_text_config().num_hidden_layers
    if layer_num >= num_layers:
        logger.warning(
            "layer_num=%d >= model depth (%d); using middle layer %d.", layer_num, num_layers, num_layers // 2
        )
        return num_layers // 2
    return layer_num


def build_context(gen, llm_wrapper=None, entailment_model=None, layer_num=15):
    """AnswerContext from a GenerationRecord; `llm_wrapper` may be None if no metric needs the model."""
    sequence = torch.tensor(gen.sequence, dtype=torch.long)
    ctx = AnswerContext(
        question=gen.question,
        answer=gen.response,
        answer_token_ids=sequence[gen.input_len :],
        sequence=sequence,
        input_len=gen.input_len,
        step_max_logprobs=gen.step_max_logprobs,
        layer_num=layer_num,
        sampled_responses=list(gen.sampled_responses),
        sampled_log_likelihoods=list(gen.sampled_log_likelihoods),
        entailment_model=entailment_model,
    )
    if llm_wrapper is not None:
        ctx.model, ctx.tokenizer, ctx.device = llm_wrapper.model, llm_wrapper.tokenizer, llm_wrapper.device
    return ctx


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


def score_generation(gen, metrics, llm_wrapper=None, entailment_model=None, layer_num=15):
    """Computes `metrics` for one GenerationRecord. Returns (ctx, metrics dict)."""
    ctx = build_context(gen, llm_wrapper, entailment_model, layer_num)
    if FORWARD in required_inputs(metrics) and llm_wrapper is not None and ctx.n_answer_tokens > 0:
        run_forward(llm_wrapper, ctx, layer_num)
    return ctx, compute_metrics(metrics, ctx)


def score_generations(
    generations, metrics, save_file, llm_wrapper=None, entailment_model=None, layer_num=15, resume=True, run_id="adhoc"
):
    """Scores GenerationRecords (all of one model) and appends a Record per generation to `save_file`."""
    if not generations:
        return
    model_id = generations[0].model
    if any(g.model != model_id for g in generations):
        raise ValueError("score_generations expects generations of a single model.")
    if llm_wrapper is not None:
        if llm_wrapper.model_id != model_id:
            raise ValueError(f"Generations are from {model_id}, but the loaded model is {llm_wrapper.model_id}.")
        layer_num = resolve_layer(llm_wrapper.model, layer_num)
    if SAMPLES in required_inputs(metrics) and entailment_model is None:
        logger.warning("No entailment model given: sampling metrics are skipped.")

    done = {}
    todo = []
    for gen in generations:
        if resume and gen.dataset not in done:
            done[gen.dataset] = completed_indices(save_file, model_id, gen.dataset)
        if not resume or gen.sample_index not in done[gen.dataset]:
            todo.append(gen)
    if len(todo) < len(generations):
        logger.info("Resuming: %d records already in %s, skipping them.", len(generations) - len(todo), save_file)

    logger.info("Scoring %d generations of %s", len(todo), model_id)
    for gen in tqdm(todo):
        ctx, results = score_generation(gen, metrics, llm_wrapper, entailment_model, layer_num)
        record = Record(
            run_id=run_id,
            model=gen.model,
            dataset=gen.dataset,
            sample_index=gen.sample_index,
            question=gen.question,
            response=gen.response,
            ground_truth=gen.ground_truth,
            metrics=results,
            sampled_responses=gen.sampled_responses,
            # computed lazily, only if a sampling metric ran
            semantic_ids=ctx.__dict__.get("semantic_ids"),
            generation_run_id=gen.run_id,
        )
        with open(save_file, "a", encoding="utf-8") as f:
            f.write(record.to_json() + "\n")
