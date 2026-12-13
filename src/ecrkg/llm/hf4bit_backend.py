"""Optional transformers + bitsandbytes (NF4, 4-bit) backend for M_ext.

Alternative to the Ollama backend. NF4 quantisation (bitsandbytes) differs
from GGUF Q4_K_M (Ollama), so outputs are not guaranteed to be identical.
The model is gated on Hugging Face; authentication uses the standard
``huggingface_hub`` mechanism (``HF_TOKEN``). Requires
``requirements-extract.txt``.

Decoding: ``temperature == 0`` -> greedy decoding; no options -> the model's
own generation config. Prompts given to :meth:`complete` are sent as a single
user turn through the chat template (as Ollama does for instruct models).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .base import Message


class HF4BitLLM:
    def __init__(self, model: str, device_map: str = "auto", max_new_tokens: int = 1024):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, quantization_config=quant, device_map=device_map
        ).eval()
        self.max_new_tokens = max_new_tokens

    def _generate(self, messages: List[Message], options: Optional[Dict]) -> str:
        options = dict(options or {})
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        kwargs: Dict = {"max_new_tokens": int(options.pop("num_predict", self.max_new_tokens))}
        if "temperature" in options:
            t = float(options.pop("temperature"))
            if t == 0.0:
                kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            else:
                kwargs.update(do_sample=True, temperature=t)
        if "seed" in options:
            self.torch.manual_seed(int(options.pop("seed")))
        with self.torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        new_tokens = out[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def complete(self, prompt: str, options: Dict | None = None) -> str:
        return self._generate([{"role": "user", "content": prompt}], options)

    def chat(self, messages: List[Message], options: Dict | None = None) -> str:
        return self._generate(list(messages), options)
