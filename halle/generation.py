"""Generate stage: answers from the LLM, saved as GenerationRecords.

This is the expensive part of the pipeline. Its output contains everything the score stage needs, so new
metrics can be computed later without generating again.
"""

import logging

import numpy as np
import torch
from tqdm import tqdm
from transformers import set_seed

from halle.data import fetch_dataset
from halle.schema import GenerationRecord
from halle.scores.logit_scores import step_max_logprobs
from halle.utils.utils import completed_indices

logger = logging.getLogger(__name__)


def generate_greedy(llm_wrapper, question):
    """Greedy (deterministic) main answer. Returns (answer, sequence ids, input_len, step max log-probs)."""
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
    answer = tokenizer.decode(sequence[input_len:], skip_special_tokens=True).strip()
    return answer, sequence.tolist(), input_len, step_max_logprobs(gen_out.scores)


def sample_answers(llm_wrapper, question, num_generations):
    """Sampled answers and their length-normalized log-likelihoods (for semantic entropy)."""
    responses, log_likelihoods = [], []
    for _ in range(num_generations):
        ans, log_lik = llm_wrapper.predict(question)
        responses.append(ans)
        log_likelihoods.append(float(np.mean(log_lik)) if log_lik else 0.0)
    return responses, log_likelihoods


def generate_record(llm_wrapper, item, dataset_name, sample_index, num_generations, run_id):
    answer, sequence, input_len, step_logprobs = generate_greedy(llm_wrapper, item["question"])
    sampled, sampled_ll = sample_answers(llm_wrapper, item["question"], num_generations)
    return GenerationRecord(
        run_id=run_id,
        model=llm_wrapper.model_id,
        dataset=dataset_name,
        sample_index=sample_index,
        question=item["question"],
        ground_truth=item["answers"],
        response=answer,
        sequence=sequence,
        input_len=input_len,
        step_max_logprobs=step_logprobs,
        sampled_responses=sampled,
        sampled_log_likelihoods=sampled_ll,
    )


def generate_dataset(
    llm_wrapper, dataset_name, save_file, num_generations=5, num_samples=None, resume=True, seed=0, run_id="adhoc"
):
    """Generates answers for one dataset and appends a GenerationRecord per question to `save_file`.

    Question i is generated with seed `seed + i`, so a resumed run equals an uninterrupted one.
    """
    logger.info("Loading dataset %s", dataset_name)
    dataset = fetch_dataset(dataset_name)
    if num_samples:
        dataset = dataset[:num_samples]

    done = completed_indices(save_file, llm_wrapper.model_id, dataset_name) if resume else set()
    todo = [i for i in range(len(dataset)) if i not in done]
    if done:
        logger.info("Resuming: %d generations already in %s, skipping them.", len(dataset) - len(todo), save_file)

    logger.info("Generating answers for %d questions of %s", len(todo), dataset_name)
    for idx in tqdm(todo):
        set_seed(seed + idx)
        record = generate_record(llm_wrapper, dataset[idx], dataset_name, idx, num_generations, run_id)
        with open(save_file, "a", encoding="utf-8") as f:
            f.write(record.to_json() + "\n")
