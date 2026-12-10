"""The Hugging Face chat model (Qwen2.5 by default; set RAG_MODEL to change it)."""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.environ.get('RAG_MODEL', 'Qwen/Qwen2.5-1.5B-Instruct')


def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


class LLM:
    def __init__(self, model_name=MODEL_NAME, device=None):
        self.model_name = model_name
        self.device = device or pick_device()
        dtype = torch.float16 if self.device in ('cuda', 'mps') else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def generate(self, messages, max_new_tokens=120):
        """Chat messages -> the model's reply (greedy, so the same question gives the same answer)."""
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[0][inputs['input_ids'].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
