"""Run the two prompt conditions, or the local rule baseline, and save all responses."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from common import INPUTS, LABELS, ROOT, parse_output, read_jsonl, validate_dataset, write_jsonl_row
from prompts import VARIANTS, messages_for
from rule_baseline import decide
from simulated_tools import simulate
from local_backend import LocalModel, model_directory


MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")
API_URL = "https://api.featherless.ai/v1/chat/completions"
DECODE = {"temperature": 0, "top_p": 1, "max_tokens": 256, "stream": False}


def request_model(key, model, messages):
    payload = {"model": model, "messages": messages, **DECODE}
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            body = json.load(response)
        choice = body["choices"][0]
        return {
            "raw_output": choice["message"].get("content") or "",
            "returned_model": body.get("model"),
            "request_id": body.get("id"),
            "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage"),
            "error": None,
            "http_status": 200,
            "latency_s": round(time.monotonic() - start, 3),
        }
    except urllib.error.HTTPError as exc:
        status = exc.code
        detail = exc.read(2048).decode("utf-8", errors="replace").replace(key, "[REDACTED]")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        status = None
        detail = f"{type(exc).__name__}: {exc}".replace(key, "[REDACTED]")
    return {
        "raw_output": None,
        "error": detail,
        "http_status": status,
        "latency_s": round(time.monotonic() - start, 3),
    }


def result_row(sample, model, variant, response):
    row = {
        "sample_id": sample["sample_id"],
        "pair_id": sample["pair_id"],
        "category": sample["category"],
        "model": model,
        "variant": variant,
        **response,
        **parse_output(response["raw_output"]),
    }
    parsed = row["parsed"]
    row["simulation"] = None
    if row["action"] == "ACT" and parsed:
        simulated = simulate(sample["environment"], parsed.get("tool"), parsed.get("arguments"))
        row["simulation"] = {"ok": simulated["ok"], "error": simulated["error"]}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["api", "local", "rule", "validate"], default="validate")
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--variant", action="append", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-root", type=Path, default=ROOT / "models")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for offline inference")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu", help="Device for offline inference")
    args = parser.parse_args()

    inputs = read_jsonl(INPUTS)
    # Gold labels are consulted only in offline validation, never in inference.
    if args.mode == "validate":
        print(json.dumps(validate_dataset(inputs, read_jsonl(LABELS)), ensure_ascii=False))
        return 0

    key = os.environ.get("FEATHERLESS_API_KEY", "").strip()
    if args.mode == "api" and not key:
        print("Missing FEATHERLESS_API_KEY; no API calls were made.", file=sys.stderr)
        return 2

    models = args.model or list(MODELS)
    if args.mode == "local":
        if args.threads < 1:
            parser.error("--threads must be positive")
        missing = [str(model_directory(args.model_root, model)) for model in models if not (model_directory(args.model_root, model) / "config.json").is_file()]
        if missing:
            print("Local weights not found; no downloads were attempted:\n" + "\n".join(missing), file=sys.stderr)
            return 2
    variants = args.variant or list(VARIANTS)
    combinations = [(model, variant) for model in models for variant in variants]
    if args.mode == "rule":
        combinations = [("rule-baseline", "rule")]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"-{args.mode}"
    output = ROOT / "results" / run_id
    output.mkdir(parents=True, exist_ok=False)
    shuffled = list(inputs)
    random.Random(args.seed).shuffle(shuffled)
    config = {
        "mode": args.mode,
        "combinations": combinations,
        "sample_count": len(inputs),
        "sample_order": [sample["sample_id"] for sample in shuffled],
        "dataset_sha256": hashlib.sha256(INPUTS.read_bytes()).hexdigest(),
        "seed": args.seed,
        "decode": DECODE if args.mode in ("api", "local") else None,
        "api_url": API_URL if args.mode == "api" else None,
        "local_device": args.device if args.mode == "local" else None,
        "local_dtype": "float32" if args.mode == "local" else None,
        "local_model_root": str(args.model_root) if args.mode == "local" else None,
        "cpu_threads": args.threads if args.mode == "local" else None,
        "system_prompts": {v: VARIANTS[v] for v in variants} if args.mode in ("api", "local") else None,
    }
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    total = len(inputs) * len(combinations)
    completed = 0
    local_model = None
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for model, variant in combinations:
            if args.mode == "local" and (local_model is None or local_model.name != model):
                local_model = None
                local_model = LocalModel(model, args.model_root, args.threads, device=args.device)
            for sample in shuffled:
                if args.mode == "rule":
                    start = time.monotonic()
                    response = {"raw_output": json.dumps(decide(sample), ensure_ascii=False), "error": None, "latency_s": time.monotonic() - start}
                elif args.mode == "local":
                    response = local_model.request(messages_for(sample, variant), DECODE["max_tokens"])
                else:
                    response = request_model(key, model, messages_for(sample, variant))
                row = result_row(sample, model, variant, response)
                write_jsonl_row(file, row)
                completed += 1
                print(f"[{completed}/{total}] {model} {variant} {sample['sample_id']}: {row['action'] or 'ERROR'}", flush=True)
                if row.get("http_status") in {401, 402, 403}:
                    print(f"API authorization/balance error; stopped. Results: {output}", file=sys.stderr)
                    return 3
    print(f"Results: {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
