"""Self-evaluation scores: the model judges its own answer."""

import torch


def _first_token_ids(tokenizer, words):
    ids = set()
    for w in words:
        enc = tokenizer.encode(w, add_special_tokens=False)
        if enc:
            ids.add(enc[0])
    return sorted(ids)


def calculate_p_true(model, tokenizer, question, answer, device):
    """Asks the model itself whether `answer` is a correct answer to `question`.

    Returns P(True) / (P(True) + P(False)) for the first token of the model's reply.
    """
    ptrue_question = (
        f"Question: {question}\n"
        f"Proposed Answer: {answer}\n"
        "Is the proposed answer to the question true or false? "
        "Answer with only one word: True or False."
    )
    messages = [{"role": "user", "content": ptrue_question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        last_token_logits = outputs.logits[:, -1, :].float()
        probs = torch.softmax(last_token_logits, dim=-1)

    true_token_ids = _first_token_ids(tokenizer, ["True", "true", " True", " true", "TRUE"])
    false_token_ids = _first_token_ids(tokenizer, ["False", "false", " False", " false", "FALSE"])

    p_true = probs[0, true_token_ids].sum().item()
    p_false = probs[0, false_token_ids].sum().item()

    return p_true / (p_true + p_false + 1e-9)
