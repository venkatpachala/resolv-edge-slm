# QLoRA training

`train.py` uses completion-only supervision with selective completion logits, gradient checkpointing, gradient accumulation, and periodic adapter checkpoints. `dataset.py` and `collator.py` handle tokenization, completion masks, padding, and sequence limits. `configure_lora.py` configures adapters; `load_model.py`, `inspect_tokenizer.py`, and `audit_tokens.py` provide diagnostics. Evaluation programs live in `evaluation/`.

Historical full run: Qwen/Qwen2.5-1.5B-Instruct, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; NF4 with double quantization and BF16 compute; LoRA rank 8, alpha 16, dropout 0.05 on `q_proj` and `v_proj`. AdamW learning rate 2e-4, weight decay 0.01, gradient clipping 1.0, microbatch 1, accumulation 8, maximum sequence length 512, seed 42, one epoch and 175 updates. There were 1,089,536 trainable parameters.

```bash
python -m training.train --mode smoke --dataset-version sft_v2 --run-name smoke-targeted-v2
python -m training.train --mode full --epochs 1 --dataset-version sft_v2 --run-name resolv-edge-v2-targeted
python -m evaluation.benchmark_adapter --run resolv-edge-v2-targeted --split validation --dataset-version sft_v2
```

Run from the repository root. CUDA and BF16 support are required by this configuration. The measured GPU was an RTX 4050 Laptop GPU with 6 GB VRAM. The original full run took 491.13 seconds with 2,188.10 MiB peak allocated memory and 2,422 MiB peak reserved memory. See `results/models/resolv-edge-v2-targeted/` for original metrics/configuration.

`requirements-original.txt` is an archival environment freeze, not a portable installer or a fully validated lock. `pyproject.toml` pins the main historical ML packages and supplies installable dependency groups. It does not promise an identical transitive environment. Install a CUDA-compatible PyTorch build for your hardware before the experiment extra.
