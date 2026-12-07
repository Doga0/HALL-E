import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SUPPORTED_FAMILIES = ("llama", "mistral", "gemma", "qwen")


def is_supported(model_id: str) -> bool:
    model_id_lower = model_id.lower()
    return any(family in model_id_lower for family in SUPPORTED_FAMILIES)


class HuggingfaceModel:
    def __init__(self, model_id: str, quantization: Optional[str] = None, max_new_tokens: int = 256):
        """
        Initializes and loads a Hugging Face chat model.

        Args:
            model_id: The full Hugging Face model ID (e.g. 'meta-llama/Llama-3.2-3B-Instruct').
            quantization: The quantization level. Can be '4bit', '8bit', or None.
            max_new_tokens: Maximum number of tokens generated per answer.
        """
        if not is_supported(model_id):
            raise ValueError(
                f"Model family for '{model_id}' is not supported. Supported: {', '.join(SUPPORTED_FAMILIES)}."
            )
        if quantization not in (None, "4bit", "8bit"):
            raise ValueError(f"Unknown quantization `{quantization}`. Use '4bit', '8bit' or None.")

        self.model_id = model_id
        self.quantization = quantization
        self.max_new_tokens = max_new_tokens

        self._load_model()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()
        self.device = next(self.model.parameters()).device

    def _load_model(self):
        tokenizer_kwargs = {}
        if "mistral" in self.model_id.lower():
            # Newer transformers versions warn about / fix a broken pre-tokenizer regex in some Mistral repos.
            tokenizer_kwargs["fix_mistral_regex"] = True
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **tokenizer_kwargs)
        except TypeError:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        model_kwargs = {
            "device_map": "auto",
            "dtype": "auto",
            # Eager attention is required to get attention weights (used by the attn_eig score).
            "attn_implementation": "eager",
        }
        if self.quantization == "8bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif self.quantization == "4bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)

        logging.info("Loading %s with %s", self.model_id, model_kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)

    def apply_template(self, question: str) -> str:
        messages = [{"role": "user", "content": question}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def encode(self, prompt: str):
        # The chat template already contains BOS tokens; don't let the tokenizer add a second one.
        return self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)

    def predict(self, question: str, temperature: float = 1.0):
        """Samples one answer and returns (answer, per-token log-likelihoods)."""
        inputs = self.encode(self.apply_template(question))
        n_input_tokens = inputs.input_ids.shape[1]

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id,
                max_new_tokens=self.max_new_tokens,
            )

        answer = self.tokenizer.decode(output.sequences[0][n_input_tokens:], skip_special_tokens=True).strip()

        # output.scores: tuple (len = n_generated) of (bs, vocab) logits for each generated token.
        transition_scores = self.model.compute_transition_scores(
            output.sequences, output.scores, normalize_logits=True
        )
        n_generated = len(output.sequences[0]) - n_input_tokens
        log_likelihoods = [score.item() for score in transition_scores[0][:n_generated]]

        return answer, log_likelihoods
