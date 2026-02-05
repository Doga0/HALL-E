import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from typing import Optional
import os
import Counter
from evaluate import load

def perplexity(logits, tok_ins, tok_lens, min_k=None):
    """Compute the perplexity of model predictions for given tokenized inputs.

    This function computes the perplexity by taking the negative log probability
    of the correct tokens and exponentiating the mean. If `min_k` is provided,
    it filters the lowest probabilities to compute a restricted perplexity.

    Args:
        logits: A list or array of model logits (samples x seq_len x vocab_size).
        tok_ins: A list of tokenized input IDs for each sample.
        tok_lens (list): A list of (start, end) indices specifying the portion of the
            sequence to evaluate.
        min_k (float, optional): A fraction of tokens to consider from the lowest
            probabilities. If not None, only these tokens are considered.

    Returns:
        np.array: An array of perplexity values for each sample.
    """
    softmax = torch.nn.Softmax(dim=-1)
    ppls = []

    for i in range(len(logits)):
        i1, i2 = tok_lens[i][0], tok_lens[i][1]
        pr = torch.log(softmax(logits[i]))[torch.arange(i1, i2) - 1, tok_ins[i][0, i1:i2]]
        if min_k is not None:
            pr = torch.topk(pr, k=int(min_k * len(pr)), largest=False).values
        ppls.append(torch.exp(-pr.mean()).item())

    return np.stack(ppls)


def logit_entropy(logits, tok_lens, top_k=None):
    """Compute the entropy of the model's output distribution over tokens.

    For each sample, this function computes the entropy of the softmax distribution
    over predicted tokens. If `top_k` is provided, only the top K predictions are considered
    when computing entropy.

    Args:
        logits: A list or array of model logits (samples x seq_len x vocab_size).
        tok_lens (list): A list of (start, end) indices specifying the portion of the
            sequence to evaluate.
        top_k (int, optional): Number of top tokens to consider for computing the entropy.
            If None, considers all tokens.

    Returns:
        np.array: An array of entropy values for each sample.
    """
    softmax = torch.nn.Softmax(dim=-1)
    scores = []

    for i in range(len(logits)):
        i1, i2 = tok_lens[i][0], tok_lens[i][1]
        
        current_logits = logits[i].detach().clone() if torch.is_tensor(logits[i]) else torch.tensor(logits[i])
        
        if top_k is None:
            l = softmax(current_logits)[i1:i2]
            scores.append((-l * torch.log(l + 1e-9)).sum(dim=-1).mean().item())
        else:
            l = current_logits[i1:i2]
            l = softmax(torch.topk(l, top_k, dim=-1).values)
            scores.append((-l * torch.log(l + 1e-9)).sum(dim=-1).mean().item())

    return np.stack(scores)


def window_logit_entropy(logits, tok_lens, top_k=None, w=1):
    """Compute the maximum average entropy in windows of tokens.

    This function computes the entropy as in `logit_entropy`, but applies a sliding window
    of width `w` over the token dimension and returns the maximum mean entropy found.

    Args:
        logits: A list or array of model logits (samples x seq_len x vocab_size).
        tok_lens (list): A list of (start, end) indices specifying the portion of the
            sequence to evaluate.
        top_k (int, optional): Number of top tokens to consider for computing the entropy.
            If None, considers all tokens.
        w (int, optional): Window size to compute local entropy. Defaults to 1.

    Returns:
        np.array: An array of maximum windowed entropy values for each sample.
    """
    softmax = torch.nn.Softmax(dim=-1)
    scores = []

    for i in range(len(logits)):
        i1, i2 = tok_lens[i][0], tok_lens[i][1]
        if top_k is None:
            l = softmax(logits[i])[i1:i2]
        else:
            l = torch.tensor(logits[i])[i1:i2].float()
            l = softmax(torch.topk(l, top_k, 1).values)

        token_entropies = (-l * torch.log(l + 1e-9)).sum(dim=-1)

        seq_len = token_entropies.size(0)
        
        if seq_len < w:
            scores.append(token_entropies.mean().item())
        else:
            windows = token_entropies.unfold(0, w, 1) 
            max_window_mean = torch.max(windows.mean(dim=1))
            scores.append(max_window_mean.item())

    return np.stack(scores)

def centered_svd_val(Z, alpha=0.001):
    """Compute the mean log singular value of a centered covariance matrix.

    This function centers the data and computes the singular value decomposition
    (SVD) of the resulting covariance matrix. It then returns the mean of the
    log singular values, regularized by `alpha`.

    Args:
        Z (torch.Tensor): A 2D tensor representing features hidden acts.
        alpha (float, optional): Regularization parameter added to the covariance matrix.
            Defaults to 0.001.

    Returns:
        float: The mean of the log singular values of the centered covariance matrix.
    """
    Z = Z.float()
    device = Z.device
    N = Z.shape[0]
    
    J = torch.eye(N, device=device) - (1 / N) * torch.ones(N, N, device=device)
    Sigma = torch.matmul(torch.matmul(Z.t(), J), Z)
    Sigma = Sigma + alpha * torch.eye(Sigma.shape[0], device=device)
    svdvals = torch.linalg.svdvals(Sigma)
    eigscore = torch.log(svdvals + 1e-9).mean()
    return eigscore

def get_svd_eval(hidden_acts, layer_num=15, tok_lens=[], use_toklens=True):
    """Evaluate hidden states at a given layer using SVD-based scoring.

    For each sample, this function extracts the hidden states at a specified layer,
    optionally slices them according to `tok_lens`, and computes the SVD-based score.

    Args:
        hidden_acts (list): A list of tuples, each containing hidden states for all layers
            for a single sample.
        layer_num (int, optional): The layer index to evaluate. Defaults to 15.
        tok_lens (list, optional): A list of (start, end) indices for each sample to slice
            the hidden states. Defaults to [].
        use_toklens (bool, optional): Whether to slice the hidden states using `tok_lens`.
            Defaults to True.

    Returns:
        np.array: An array of SVD-based scores for each sample.
    """
    svd_scores = []
    for i in range(len(hidden_acts)):
        Z = hidden_acts[i][layer_num]

        if Z.dim() == 3:
            Z = Z.squeeze(0)

        if use_toklens and tok_lens[i]:
            i1, i2 = tok_lens[i][0], tok_lens[i][1]
            Z = Z[i1:i2, :]

        Z = torch.transpose(Z, 0, 1)
        svd_scores.append(centered_svd_val(Z).item())
    # print("Sigma matrix shape:",Z.shape[1])
    return np.stack(svd_scores)


def get_attn_eig_prod(attns, layer_num=15, tok_lens=[], use_toklens=True, eps=1e-9):
    attn_scores = []

    for i in range(len(attns)):
        layer_attn = attns[i][layer_num]
        
        if layer_attn.dim() == 4:
            layer_attn = layer_attn.squeeze(0)
            
        num_heads = layer_attn.shape[0]
        head_scores_list = []
        
        for attn_head_num in range(num_heads):
            Sigma = layer_attn[attn_head_num]

            if use_toklens and i < len(tok_lens) and tok_lens[i]:
                i1, i2 = tok_lens[i][0], tok_lens[i][1]
                if i2 > i1:
                    Sigma = Sigma[i1:i2, i1:i2]
                else:
                    continue 

            diag = torch.diagonal(Sigma, 0)
            
            valid_diag = diag.abs().float() + eps
            
            log_diag = torch.log(valid_diag)
            
            mask = torch.isfinite(log_diag)
            if mask.any():
                head_score = log_diag[mask].mean()
                head_scores_list.append(head_score.item())
            else:
                head_scores_list.append(0.0) 

        if head_scores_list:
            final_sample_score = np.mean(head_scores_list)
        else:
            final_sample_score = 0.0 
            
        attn_scores.append(final_sample_score)
        
    return np.stack(attn_scores)


def get_lenghthNormalized_entropy(batch_scores, num_tokens):
    seq_entropy = np.zeros(len(num_tokens))
    for ind1, logits in enumerate(batch_scores):
        for ind2, seq_logits in enumerate(logits):
            if ind1 < num_tokens[ind2]:
                conf, _ = torch.max(seq_logits.softmax(0), dim=0)
                seq_entropy[ind2] = seq_entropy[ind2] + np.log(conf.cpu().numpy())
    normalized_entropy = 0
    for ind, entropy in enumerate(seq_entropy):
        normalized_entropy += entropy/num_tokens[ind]
    normalized_entropy = -1.0* normalized_entropy/len(num_tokens)
    return normalized_entropy


def get_length_statistics(token_lengths):
    """
    Calculates the mean and standard deviation of the lengths of generated sequences.

    Args:
        token_lengths (list or np.array): A list where each element is the
                                          number of tokens in a single generated response.

    Returns:
        tuple: (mean_length, std_dev_length)
    """
    if not token_lengths or len(token_lengths) == 0:
        return 0.0, 0.0

    lengths_array = np.array(token_lengths)

    mean_length = np.mean(lengths_array)
    std_dev_length = np.std(lengths_array)

    return mean_length, std_dev_length

def probability_margin(logits, tok_lens):

    softmax = torch.nn.Softmax(dim=-1)
    scores = []

    for i in range(len(logits)):
        i1, i2 = tok_lens[i][0], tok_lens[i][1]
        l = logits[i][i1:i2]

        if l.size(0) == 0:
            scores.append(0.0)
            continue

        probs = softmax(l.float())

        top2_probs = torch.topk(probs, k=2, dim=-1).values
        margins = top2_probs[:, 0] - top2_probs[:, 1]
        scores.append(margins.mean().item())

    return np.stack(scores)

def calculate_p_true(model, tokenizer, question, answer, device):
    ptrue_prompt = f"""
        Question: {question}\nProposed Answer: {answer}
        Is the proposed answer to the question true or false? Answer with only one word true/false.
        True or False:
    """

    inputs = tokenizer(ptrue_prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        last_token_logits = outputs.logits[:, -1, :]
        probs = torch.softmax(last_token_logits, dim=-1)

        true_token_ids = [tokenizer.encode(t, add_special_tokens=False)[-1] for t in ["True", "true", " Yes"]]
        false_token_ids = [tokenizer.encode(t, add_special_tokens=False)[-1] for t in ["False", "false", " No"]]

        p_true = probs[0, true_token_ids].sum().item()
        p_false = probs[0, false_token_ids].sum().item()

        rel_p_true = p_true / (p_true + p_false + 1e-9)

    return rel_p_true

def get_length_normalized_unique_ngrams(text, n=3):
   
    tokens = text.split()
    if len(tokens) < n:
        return 1.0 

    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    total_ngrams = len(ngrams)
    unique_ngrams = len(set(ngrams))

    return unique_ngrams / total_ngrams

def get_internal_ngram_overlap(text, n=3):
    
    tokens = text.split()
    if len(tokens) < n:
        return 0.0

    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    total_ngrams = len(ngrams)

    counts = Counter(ngrams)

    overlap_count = sum(count - 1 for count in counts.values() if count > 1)

    return overlap_count / total_ngrams

def calculate_bertscore(generated_answer, ground_truth):
    predictions = []
    references = []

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
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    return max(results["f1"])

# ----- Semantic Entropy -----

def get_semantic_ids(strings_list, entailment_model, strict_entailment=False, example=None):
    """Group list of predictions into semantic meaning."""

    def are_equivalent(text1, text2):

        implication_1 = entailment_model.check_implication(text1, text2, example=example)
        implication_2 = entailment_model.check_implication(text2, text1, example=example) 
        assert (implication_1 in [0, 1, 2]) and (implication_2 in [0, 1, 2])

        if strict_entailment:
            semantically_equivalent = (implication_1 == 2) and (implication_2 == 2)

        else:
            implications = [implication_1, implication_2]
            # Check if none of the implications are 0 (contradiction) and not both of them are neutral.
            semantically_equivalent = (0 not in implications) and ([1, 1] != implications)

        return semantically_equivalent

    # Initialise all ids with -1.
    semantic_set_ids = [-1] * len(strings_list)
    # Keep track of current id.
    next_id = 0
    for i, string1 in enumerate(strings_list):
        # Check if string1 already has an id assigned.
        if semantic_set_ids[i] == -1:
            # If string1 has not been assigned an id, assign it next_id.
            semantic_set_ids[i] = next_id
            for j in range(i+1, len(strings_list)):
                # Search through all remaining strings. If they are equivalent to string1, assign them the same id.
                if are_equivalent(string1, strings_list[j]):
                    semantic_set_ids[j] = next_id
            next_id += 1

    assert -1 not in semantic_set_ids

    return semantic_set_ids


def logsumexp_by_id(semantic_ids, log_likelihoods, agg='sum_normalized'):
    """Sum probabilities with the same semantic id.

    Log-Sum-Exp because input and output probabilities in log space.
    """
    unique_ids = sorted(list(set(semantic_ids)))
    assert unique_ids == list(range(len(unique_ids)))
    log_likelihood_per_semantic_id = []

    for uid in unique_ids:
        # Find positions in `semantic_ids` which belong to the active `uid`.
        id_indices = [pos for pos, x in enumerate(semantic_ids) if x == uid]
        # Gather log likelihoods at these indices.
        id_log_likelihoods = [log_likelihoods[i] for i in id_indices]
        if agg == 'sum_normalized':
            # log_lik_norm = id_log_likelihoods - np.prod(log_likelihoods)
            log_lik_norm = id_log_likelihoods - np.log(np.sum(np.exp(log_likelihoods)))
            logsumexp_value = np.log(np.sum(np.exp(log_lik_norm)))
        else:
            raise ValueError
        log_likelihood_per_semantic_id.append(logsumexp_value)

    return log_likelihood_per_semantic_id

def predictive_entropy_rao(log_probs):
    entropy = -np.sum(np.exp(log_probs) * log_probs)
    return entropy


def cluster_assignment_entropy(semantic_ids):
    """Estimate semantic uncertainty from how often different clusters get assigned.

    We estimate the categorical distribution over cluster assignments from the
    semantic ids. The uncertainty is then given by the entropy of that
    distribution. This estimate does not use token likelihoods, it relies soley
    on the cluster assignments. If probability mass is spread of between many
    clusters, entropy is larger. If probability mass is concentrated on a few
    clusters, entropy is small.

    Input:
        semantic_ids: List of semantic ids, e.g. [0, 1, 2, 1].
    Output:
        cluster_entropy: Entropy, e.g. (-p log p).sum() for p = [1/4, 2/4, 1/4].
    """

    n_generations = len(semantic_ids)
    counts = np.bincount(semantic_ids)
    probabilities = counts/n_generations
    assert np.isclose(probabilities.sum(), 1)
    entropy = - (probabilities * np.log(probabilities)).sum()
    return entropy