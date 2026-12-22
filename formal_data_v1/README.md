# Formal clarification data v1

Training data: `train/train_standard.jsonl` and `train/train_paired.jsonl`. Each has 400 chat records, exactly `messages` (system, user, assistant). The labels are supervised output only; train loaders must read one explicitly selected file only. Mask system and user tokens; supervise assistant tokens and the end-of-turn token.

Validation: `validation/inputs.jsonl`, `validation/labels.jsonl` (50 entries). Test: `test/inputs.jsonl`, `test/labels.jsonl` (100 entries). Evaluate each from its input JSONL; never include split metadata, label files, or audit information in the model prompt. Test data is frozen and must not be used for checkpoint selection. Pilot50 is a separate diagnostic, excluded from this dataset.

`audit/` contains provenance, group splits, both training-arm and evaluation master audit records, all automatic checks and a stratified self-review manifest. Each evaluated template cluster belongs to exactly one split. The training arms share underlying family counts and category/label/operation distributions, not exact visible inputs. Paired data uses a one-factor change; standard data uses independently instantiated paths within the same family. Both use ordinary SFT loss, no contrastive loss.

Generation source: `build_formal.py`. On the school project, run the existing nlp2026 Python against this script to recreate the unreviewed generated data in a new `rebuild/` directory. The frozen v1 is the audited export. `token_audit.py` computes token counts using the locally stored Qwen tokenizer without loading model weights.

No training has been run. The review is Codex self-review of programmatically generated instances, not independent human annotation. The formal dataset is synthetic and template-based; final performance claims should be limited to the evaluated simulated task space.
