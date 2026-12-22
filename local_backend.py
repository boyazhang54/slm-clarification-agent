"""Optional offline CPU inference with existing, explicitly downloaded weights."""

import os
import time
from pathlib import Path


def model_directory(root, model):
    return Path(root) / model.split("/", 1)[1]


class LocalModel:
    def __init__(self, model, root, threads):
        # GPU status on the shared host is currently unverified. Use CPU only.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = model
        path = model_directory(root, model)
        torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.float32,
        ).to("cpu").eval()

    def request(self, messages, max_tokens):
        start = time.monotonic()
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(text, return_tensors="pt")
            input_length = inputs["input_ids"].shape[-1]
            with self.torch.inference_mode():
                tokens = self.model.generate(
                    **inputs, do_sample=False, max_new_tokens=max_tokens,
                    pad_token_id=self.tokenizer.eos_token_id,
                    temperature=None, top_p=None, top_k=None,
                )
            generated = tokens[0, input_length:]
            return {
                "raw_output": self.tokenizer.decode(generated, skip_special_tokens=True),
                "returned_model": self.name,
                "finish_reason": "length" if len(generated) == max_tokens else "stop",
                "usage": {"prompt_tokens": input_length, "completion_tokens": len(generated)},
                "error": None,
                "latency_s": round(time.monotonic() - start, 3),
            }
        except (RuntimeError, ValueError) as exc:
            return {"raw_output": None, "error": f"{type(exc).__name__}: {exc}", "latency_s": round(time.monotonic() - start, 3)}
