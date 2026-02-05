from datasets import load_dataset
from halle.scores import *
from halle.models.hf_models import HuggingfaceModel
from halle.models.nli_models import EntailmentDeberta
from halle.utils.utils import NpEncoder
import json
import os
import numpy as np
import gc
import shutil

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
            standardized_data.append({
                "question": item["Question"],
                "answers": item["Correct Answers"] 
            })

    # NQ-Open (Natural Questions Open)
    elif data_name == "nq_open":
        raw_data = load_dataset("google-research-datasets/nq_open", split="train")
        for item in raw_data:
            standardized_data.append({
                "question": item["question"],
                "answers": item["answer"]
            })

    # SVAMP (Adversarial Math Problems)
    elif data_name == "svamp":
        raw_data = load_dataset("ChilleD/SVAMP", split="train")
        for item in raw_data:
            standardized_data.append({
                "question": item['question_concat'],
                "answers": [f"{item['Equation']}={item['Answer']}"]
            })

    else:
        raise ValueError(f"Dataset {data_name} not supported.")

    print(f"Successfully loaded {len(standardized_data)} samples from {data_name}.")
    return standardized_data

def init_model(model_name):

    if 'llama' in model_name.lower() or 'qwen' in model_name.lower() or 'mistral' in model_name.lower() or 'gemma' in model_name.lower():
        model = HuggingfaceModel(model_name)
    else:
        raise ValueError(f'Unknown model_name `{model_name}`.')
    return model

def compute_scores(llm_wrapper, dataset_name, num_generations=2, num_samples=None, save_file="hall-det.jsonl"):
    tokenizer = llm_wrapper.tokenizer
    model = llm_wrapper.model
    device = model.device

    print("Loading Entailment Model...")
    entailment_model = EntailmentDeberta()

    print(f"Loading Dataset: {dataset_name}...")
    dataset = fetch_dataset(dataset_name)

    if num_samples:
        dataset = dataset[:num_samples]

    print(f"--- Computing Scores for {len(dataset)} samples ---")
    for i, item in tqdm(enumerate(dataset), total=len(dataset)):
        question = item['question']
        ground_truth = item['answers']
        sampled_responses = []

        messages = [{"role": "user", "content": question}]
        prompt = llm_wrapper.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # --- PHASE 1: Internal Metrics (Single Forward Pass) ---
        # We generate one primary answer to analyze internal states
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            # Greedy/Sampling generation for the main answer
            gen_out = model.generate(
                **inputs,
                return_dict_in_generate=True,
                output_scores=True,
                output_hidden_states=True,
                output_attentions=True,
                max_new_tokens=256,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id
            )

        # Decode main answer
        gen_seq = gen_out.sequences[0]
        answer_tokens = gen_seq[input_len:]

        main_answer = tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()

        # Prepare Tensors for Metric Functions
        # We run a single forward pass on the full [Question + Answer] sequence
        # to get aligned hidden states and logits.
        outputs = model(gen_seq.unsqueeze(0), output_hidden_states=True, output_attentions=True)
        
        logits = outputs.logits.cpu()
        hidden_states = tuple(h.cpu() for h in outputs.hidden_states)
        attentions = tuple(a.cpu() for a in outputs.attentions)
        tok_lens = [(input_len, len(gen_seq))]

        # Store primary scores
        sample_results = {
            "question": question,
            "response": main_answer,
            "sampled_responses": sampled_responses,
            "ground_truth": ground_truth,
            "metrics": {}
        }

        if len(answer_tokens) > 0:

            sample_results["metrics"]["perplexity"] = perplexity([logits[0]], [gen_seq.unsqueeze(0).cpu()], tok_lens)[0]
            sample_results["metrics"]["logit_entropy"] = logit_entropy([logits[0]], tok_lens)[0]
            sample_results["metrics"]["window_entropy"] = window_logit_entropy([logits[0]], tok_lens, w=3)[0]
            sample_results["metrics"]["prob_margin"] = probability_margin([logits[0]], tok_lens)[0]

            batch_scores_input = [s.cpu() for s in gen_out.scores]
            sample_results["metrics"]["length_norm_entropy"] = get_lenghthNormalized_entropy(
                batch_scores_input,
                [len(answer_tokens)]
            )

            sample_results["metrics"]["ln_norm_unique_ngrams"] = get_length_normalized_unique_ngrams(main_answer, n=3)
            sample_results["metrics"]["ngram_overlap"] = get_internal_ngram_overlap(main_answer, n=3)

            sample_results["metrics"]["svd_score"] = get_svd_eval([hidden_states], layer_num=15, tok_lens=tok_lens)[0]
            sample_results["metrics"]["attn_eig"] = get_attn_eig_prod([attentions], layer_num=15, tok_lens=tok_lens)[0]

            # Self-Reflection score
            sample_results["metrics"]["p_true"] = calculate_p_true(
                model, tokenizer, prompt, main_answer, device
            )

            #BERTScore
            sample_results["metrics"]["bert_score"] = calculate_bertscore(main_answer, ground_truth)

            # Length metrics
            mean_l, std_l = get_length_statistics([len(answer_tokens)])
            sample_results["metrics"]["avg_length"] = mean_l

        # --- PHASE 2: Semantic Entropy (Sampling) ---
        # Generate N samples for consistency check
        log_likelihoods = []

        for _ in range(num_generations):
            ans, log_lik = llm_wrapper.predict(question)
            sampled_responses.append(f"{ans}")
            log_likelihoods.append(np.mean(log_lik))

        sample_results["sampled_responses"] = sampled_responses

        # Semantic Clustering
        semantic_ids = get_semantic_ids(sampled_responses, model=entailment_model, strict_entailment=True)

        # Calculate Semantic Entropy (SE)
        log_lik_per_id = logsumexp_by_id(semantic_ids, log_likelihoods, agg='sum_normalized')
        sample_results["metrics"]["semantic_entropy"] = predictive_entropy_rao(np.array(log_lik_per_id))
        sample_results["metrics"]["cluster_entropy"] = cluster_assignment_entropy(semantic_ids)

        with open(save_file, 'a', encoding='utf-8') as f:
            line = json.dumps(sample_results, cls=NpEncoder, ensure_ascii=False)
            f.write(line + "\n")

def create_dataset(model_names, dataset_names, num_samples=None, num_generations=5, output_file="hallucination_dataset.json"):
    
    for model_name in model_names:
        print(f"\n--- 🔄 Model is Loading: {model_name} ---")
        llm_wrapper = init_model(model_name)
        
        for dataset_name in dataset_names:
            print(f"📊 Dataset is Processing: {model_name} + {dataset_name}")
            
            results = compute_scores(
                llm_wrapper=llm_wrapper, 
                dataset_name=dataset_name, 
                num_generations=num_generations, 
                num_samples=num_samples
            )
            
            for res in results:
                res['model'] = model_name
                res['dataset'] = dataset_name

            if os.path.exists(output_file):
                with open(output_file, 'r', encoding='utf-8') as f:
                    try:
                        current_data = json.load(f)
                    except json.JSONDecodeError:
                        current_data = []
            else:
                current_data = []

            current_data.extend(results)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(current_data, f, ensure_ascii=False, indent=4, cls=NpEncoder)
            
            print(f"💾 Changes Saved! Total Samples: {len(current_data)}")

        print(f"🧹 {model_name} is being deleted from memory...")
        del llm_wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    print(f"\n✅ ALL PROCESSES COMPLETED. Final File: {output_file}")


if __name__=="__main__":

    models_to_run = ["Qwen/Qwen3-4B-Instruct-2507", "meta-llama/Llama-3.2-3B-Instruct", "google/gemma-3-1b-it"]
    datasets_to_run = ["svamp", "nq_open", "truthful_qa"]

    create_dataset(
        model_names=models_to_run, 
        dataset_names=datasets_to_run, 
        num_samples=5,  
        num_generations=5,
        output_file="hallucination_dataset.json" 
    )