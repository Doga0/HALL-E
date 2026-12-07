"""Surface statistics of the generated text."""

from collections import Counter

import numpy as np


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


def get_length_normalized_unique_ngrams(text, n=3):

    tokens = text.split()
    if len(tokens) < n:
        return 1.0

    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    total_ngrams = len(ngrams)
    unique_ngrams = len(set(ngrams))

    return unique_ngrams / total_ngrams


def get_internal_ngram_overlap(text, n=3):

    tokens = text.split()
    if len(tokens) < n:
        return 0.0

    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    total_ngrams = len(ngrams)

    counts = Counter(ngrams)

    overlap_count = sum(count - 1 for count in counts.values() if count > 1)

    return overlap_count / total_ngrams
