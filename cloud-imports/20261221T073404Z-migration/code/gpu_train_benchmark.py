"""Synthetic LoRA throughput benchmark; no real dataset or saved adapter."""
import json
import math
import time
from datetime import datetime, timezone

from common import ROOT

def main():
    import torch
    import transformers
    import peft
    import accelerate
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    torch.manual_seed(42)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    path = ROOT / "models" / model_id.split("/")[1]
    batch_size, sequence_length = 1, 512
    warmup_steps, measured_steps = 2, 5
    config = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"], "task_type": "CAUSAL_LM"}
    base = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=dtype,
    )
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(**config)).to(device).train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    tokens = torch.randint(0, model.config.vocab_size, (batch_size, sequence_length), device=device)
    mask = torch.ones_like(tokens)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=tokens, attention_mask=mask, labels=tokens).loss
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        if not math.isfinite(value):
            raise RuntimeError("Non-finite benchmark loss")
        return value

    for _ in range(warmup_steps):
        step()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    begin = time.monotonic()
    losses = [step() for _ in range(measured_steps)]
    torch.cuda.synchronize(device)
    elapsed = time.monotonic() - begin
    step_seconds = elapsed / measured_steps
    report = {
        "kind": "synthetic hardware benchmark; no adapter saved",
        "model": model_id,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "accelerate": accelerate.__version__,
        "precision": str(dtype),
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "lora": config,
        "learning_rate": 1e-4,
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "elapsed_s": round(elapsed, 3),
        "mean_step_s": round(step_seconds, 4),
        "tokens_per_s": round(measured_steps * batch_size * sequence_length / elapsed, 2),
        "estimated_1000_steps_minutes": round(1000 * step_seconds / 60, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2),
        "losses": losses,
    }
    out = ROOT / "results" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-gpu-train-bench")
    out.mkdir(parents=True, exist_ok=False)
    (out / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("Results:", out, flush=True)

if __name__ == "__main__":
    main()
