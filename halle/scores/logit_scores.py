"""Scores computed from the token probability distribution of the generated answer."""

import numpy as np
import torch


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
    ppls = []

    for i in range(len(logits)):
        i1, i2 = tok_lens[i][0], tok_lens[i][1]
        log_probs = torch.log_softmax(logits[i].float(), dim=-1)
        pr = log_probs[torch.arange(i1, i2) - 1, tok_ins[i][0, i1:i2]]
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

        current_logits = logits[i] if torch.is_tensor(logits[i]) else torch.tensor(logits[i])
        # Logits at position t-1 are the distribution over token t.
        current_logits = current_logits[i1 - 1 : i2 - 1].float()

        if top_k is None:
            probs = softmax(current_logits)
            scores.append((-probs * torch.log(probs + 1e-9)).sum(dim=-1).mean().item())
        else:
            probs = softmax(torch.topk(current_logits, top_k, dim=-1).values)
            scores.append((-probs * torch.log(probs + 1e-9)).sum(dim=-1).mean().item())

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
        current_logits = logits[i] if torch.is_tensor(logits[i]) else torch.tensor(logits[i])
        # Logits at position t-1 are the distribution over token t.
        current_logits = current_logits[i1 - 1 : i2 - 1].float()
        if top_k is None:
            probs = softmax(current_logits)
        else:
            probs = softmax(torch.topk(current_logits, top_k, 1).values)

        token_entropies = (-probs * torch.log(probs + 1e-9)).sum(dim=-1)

        seq_len = token_entropies.size(0)

        if seq_len < w:
            scores.append(token_entropies.mean().item())
        else:
            windows = token_entropies.unfold(0, w, 1)
            max_window_mean = torch.max(windows.mean(dim=1))
            scores.append(max_window_mean.item())

    return np.stack(scores)


def probability_margin(logits, tok_lens):

    softmax = torch.nn.Softmax(dim=-1)
    scores = []

    for i in range(len(logits)):
        i1, i2 = tok_lens[i][0], tok_lens[i][1]
        # Logits at position t-1 are the distribution over token t.
        step_logits = logits[i][i1 - 1 : i2 - 1]

        if step_logits.size(0) == 0:
            scores.append(0.0)
            continue

        probs = softmax(step_logits.float())

        top2_probs = torch.topk(probs, k=2, dim=-1).values
        margins = top2_probs[:, 0] - top2_probs[:, 1]
        scores.append(margins.mean().item())

    return np.stack(scores)


def get_length_normalized_entropy(batch_scores, num_tokens):
    seq_entropy = np.zeros(len(num_tokens))
    for ind1, logits in enumerate(batch_scores):
        for ind2, seq_logits in enumerate(logits):
            if ind1 < num_tokens[ind2]:
                conf, _ = torch.max(seq_logits.float().softmax(0), dim=0)
                seq_entropy[ind2] = seq_entropy[ind2] + np.log(conf.cpu().numpy())
    normalized_entropy = 0
    for ind, entropy in enumerate(seq_entropy):
        normalized_entropy += entropy / num_tokens[ind]
    normalized_entropy = -1.0 * normalized_entropy / len(num_tokens)
    return normalized_entropy


def step_max_logprobs(step_logits):
    """Log max-probability of each generation step (input of `length_norm_entropy`).

    Args:
        step_logits: Sequence of per-step logits from `generate(output_scores=True)`, each (1, vocab).

    Returns:
        List[float]: one value per step; `-mean(...)` equals `get_length_normalized_entropy`.
    """
    out = []
    for logits in step_logits:
        conf, _ = torch.max(logits[0].float().softmax(0), dim=0)
        out.append(float(np.log(conf.cpu().numpy())))
    return out
