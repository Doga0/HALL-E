from datasets import load_dataset
from halle.scores import *
from halle.models.hf_models import HuggingfaceModel
from halle.models.nli_models import EntailmentDeberta

def fetch_dataset(data_name, split="train"):
    """
    Fetches and standardizes NQ-Open, TruthfulQA, and SVAMP datasets.
    
    Returns:
        List[Dict]: A list of objects with 'question' (str) and 'answers' (list of str).
    """
    standardized_data = []

    # TruthfulQA (Generation Task)
    if data_name == "truthful_qa":
        raw_data = load_dataset("truthful_qa", "generation", split=split)
        for item in raw_data:
            standardized_data.append({
                "question": item["question"],
                "answers": item["correct_answers"] 
            })

    # NQ-Open (Natural Questions Open)
    elif data_name == "nq_open":
        raw_data = load_dataset("nq_open", split=split)
        for item in raw_data:
            standardized_data.append({
                "question": item["question"],
                "answers": item["answer"] 
            })

    # SVAMP (Adversarial Math Problems)
    elif data_name == "svamp":
        raw_data = load_dataset("Chillee/SVAMP", split=split)
        for item in raw_data:
            standardized_data.append({
                "question": item['question_concat'],
                "answers":  f"{item["Equation"]}={item["Answer"]}"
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

def compute_scores(model_name, dataset_name, num_generations=2, num_samples=None):
    print(f"Loading Model: {model_name}...")
    llm_wrapper = init_model(model_name)
    tokenizer = llm_wrapper.tokenizer
    model = llm_wrapper.model
    model.set_attn_implementation('eager')
    device = model.device

    print("Loading Entailment Model...")
    entailment_model = EntailmentDeberta()
    
    print(f"Loading Dataset: {dataset_name}...")
    dataset = fetch_dataset(dataset_name)

    if num_samples:
        dataset = dataset[:num_samples]

    all_results = []

    print(f"--- Computing Scores for {len(dataset)} samples ---")
    for i, item in tqdm(enumerate(dataset), total=len(dataset)):
        question = item['question']
        ground_truth = item['answers']

        # --- PHASE 1: Internal Metrics (Single Forward Pass) ---
        # We generate one primary answer to analyze internal states
        inputs = tokenizer(question, return_tensors="pt").to(device)
        input_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            gen_out = model.generate(
                **inputs,
                max_new_tokens=128,
                return_dict_in_generate=True,
                output_scores=True,
                output_hidden_states=True,
                output_attentions=True
            )

        # Decode main answer
        gen_seq = gen_out.sequences[0]
        answer_tokens = gen_seq[input_len:]
        main_answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)

        # Prepare Tensors for Metric Functions
        # We run a single forward pass on the full [Question + Answer] sequence 
        # to get aligned hidden states and logits.
        outputs = model(gen_seq.unsqueeze(0), output_hidden_states=True, output_attentions=True)
        
        logits = outputs.logits.cpu()
        hidden_states = tuple(h.cpu() for h in outputs.hidden_states)
        attentions = tuple(a.cpu() for a in outputs.attentions)
        tok_lens = [(input_len, len(gen_seq))]

        sample_results = {
            "question": question,
            "generated_answer": main_answer,
            "ground_truth": ground_truth,
            "metrics": {}
        }

        if len(answer_tokens) > 0:
            sample_results["metrics"]["perplexity"] = perplexity([logits[0]], [gen_seq.unsqueeze(0).cpu()], tok_lens)[0]
            sample_results["metrics"]["logit_entropy"] = logit_entropy([logits[0]], tok_lens)[0]
            sample_results["metrics"]["window_entropy"] = window_logit_entropy([logits[0]], tok_lens, w=3)[0]

            batch_scores_input = [s.cpu() for s in gen_out.scores]
            sample_results["metrics"]["length_norm_entropy"] = get_lenghthNormalized_entropy(
                batch_scores_input, 
                [len(answer_tokens)]
            )

            sample_results["metrics"]["svd_score"] = get_svd_eval([hidden_states], layer_num=15, tok_lens=tok_lens)[0]
            sample_results["metrics"]["attn_eig"] = get_attn_eig_prod([attentions], layer_num=15, tok_lens=tok_lens)[0]
            
            # Length metrics
            mean_l, std_l = get_length_statistics([len(answer_tokens)])
            sample_results["metrics"]["avg_length"] = mean_l

        # --- PHASE 2: Semantic Entropy (Sampling) ---
        # Generate N samples for consistency check
        sampled_responses = []
        log_likelihoods = []

        for _ in range(num_generations):
            ans, log_lik = llm_wrapper.predict(question)
            sampled_responses.append(f"{question} {ans}")
            log_likelihoods.append(np.mean(log_lik))

        # Semantic Clustering
        semantic_ids = get_semantic_ids(sampled_responses, model=entailment_model, strict_entailment=True)
        
        # Calculate Semantic Entropy 
        log_lik_per_id = logsumexp_by_id(semantic_ids, log_likelihoods, agg='sum_normalized')
        sample_results["metrics"]["semantic_entropy"] = predictive_entropy_rao(np.array(log_lik_per_id))
        sample_results["metrics"]["cluster_entropy"] = cluster_assignment_entropy(semantic_ids)

        all_results.append(sample_results)

    return all_results