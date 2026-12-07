"""Scores computed from the model's internal states (hidden states, attention maps)."""

import numpy as np
import torch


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
