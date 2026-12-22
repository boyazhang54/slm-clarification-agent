"""Small offline GPU inference check for the migrated model weights."""
import gc
import json
import time
from datetime import datetime, timezone

from common import INPUTS, ROOT, parse_output, read_jsonl
from local_backend import LocalModel
from prompts import messages_for
from run_pilot import MODELS, DECODE

def main():
    import torch
    import transformers
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    sample = next(item for item in read_jsonl(INPUTS) if item["sample_id"] == "s010")
    output_dir = ROOT / "results" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-gpu-smoke")
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "torch_path": torch.__file__,
        "sample_id": sample["sample_id"],
        "variant": "vanilla",
        "precision": "float32",
        "decode": DECODE,
        "models": [],
    }
    for model_id in MODELS:
        start = time.monotonic()
        model = LocalModel(model_id, ROOT / "models", 4, device="cuda")
        torch.cuda.synchronize()
        load_s = time.monotonic() - start
        result = model.request(messages_for(sample, "vanilla"), DECODE["max_tokens"])
        usage = result.get("usage") or {}
        num_tokens = usage.get("completion_tokens", 0)
        result.update({
            "model": model_id, "load_s": round(load_s, 3),
            "tokens_per_s": round(num_tokens / result["latency_s"], 2) if num_tokens and result.get("latency_s") else None,
            **parse_output(result.get("raw_output")),
        })
        report["models"].append(result)
        (output_dir / "gpu_smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        if result.get("error") is not None:
            raise RuntimeError(result["error"])
    print("Results:", output_dir, flush=True)

if __name__ == "__main__":
    main()
