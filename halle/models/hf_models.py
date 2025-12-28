import torch
import accelerate
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    BitsAndBytesConfig,
)
from typing import Optional
import logging


class HuggingfaceModel:
    def __init__(self, model_id: str, quantization: Optional[str] = None):
        """
        Initializes and loads a Hugging Face model.

        Args:
            model_id: The full Hugging Face model ID (e.g., 'meta-llama/Llama-2-7b-chat-hf').
            quantization: The quantization level. Can be '4bit', '8bit', or None.
        """
        self.model_id = model_id
        self.quantization = quantization
        
        self.tokenizer = None
        self.model = None

        self._load_model()

        if self.tokenizer and self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.model:
            self.model.eval()
            self.device = next(self.model.parameters()).device

    def _get_quantization_kwargs(self) -> dict:
        """Builds the BitsAndBytesConfig for quantization."""
        kwargs = {"max_memory": {0: '80GIB'}}
        if self.quantization == '8bit':
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
        elif self.quantization == '4bit':
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True)
        return kwargs

    def _load_model(self):
        """Dispatches to the correct model loader based on the model ID."""
        model_id_lower = self.model_id.lower()
        
        # Determine the model family from the ID string
        if 'llama' in model_id_lower:
            self._load_llama(self.model_id)
        elif 'mistral' in model_id_lower:
            self._load_mistral(self.model_id)
        elif 'gemma' in model_id_lower:
            self._load_gemma(self.model_id)
        elif 'qwen' in model_id_lower:
            self._load_qwen(self.model_id)
        else:
            raise ValueError(f"Model family for '{self.model_id}' could not be determined or is not supported.")

    def _load_llama(self, model_id: str):
        """Loads a Llama model."""
        kwargs = self._get_quantization_kwargs()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, device_map="auto")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", **kwargs
        )

    def _load_mistral(self, model_id: str):
        """Loads a Mistral model."""
        kwargs = self._get_quantization_kwargs()
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, device_map='auto')
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map='auto', trust_remote_code=True, fix_mistral_regex=True, **kwargs
        )

    def _load_gemma(self, model_id: str):
        """Loads a Gemma model."""
        kwargs = self._get_quantization_kwargs()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map='auto', **kwargs
        )

    def _load_qwen(self, model_id: str):
        """Loads a Qwen model."""
        kwargs = self._get_quantization_kwargs()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map='auto', trust_remote_code=True, **kwargs
        )
        
    def predict(self, question):
        inputs = self.tokenizer(question, return_tensors="pt").to(self.device)
        n_input_tokens = inputs.input_ids.shape[1]

        with torch.no_grad():
          output = self.model.generate(
              **inputs,
              do_sample=True,
              return_dict_in_generate=True,
              output_scores=True,
              output_hidden_states=True,
              temperature=1,
              eos_token_id=self.tokenizer.eos_token_id,
              pad_token_id=self.tokenizer.pad_token_id,
              max_new_tokens=512
          )

        full_answer = self.tokenizer.decode(output.sequences[0], skip_special_tokens=True)

        if full_answer.startswith(question):
          question_offset = len(question)

        answer = full_answer[question_offset:]

        n_generated = len(output.sequences[0]) - n_input_tokens

        # Get log_likelihoods.
        # outputs.scores are the logits for the generated token.
        # outputs.scores is a tuple of len = n_generated_tokens.
        # Each entry is shape (bs, vocabulary size).
        # outputs.sequences is the sequence of all tokens: input and generated.
        transition_scores = self.model.compute_transition_scores(
            output.sequences, output.scores, normalize_logits=True)
        # Transition_scores[0] only contains the scores for the first generated tokens.

        log_likelihoods = [score.item() for score in transition_scores[0]]
        if len(log_likelihoods) == 1:
            logging.warning('Taking first and only generation for log likelihood!')
            log_likelihoods = log_likelihoods
        else:
            log_likelihoods = log_likelihoods[:n_generated]

        if len(log_likelihoods) == 0:
            raise ValueError

        return answer, log_likelihoods