# Final V3 research experiment scripts

These scripts preserve the original controlled post-training
ablation and classical classifier experiment implementations.

They are historical research reproduction sources, not
self-contained standalone benchmark commands.

## Requirements

- Separately authorized original SFT training and validation data.
- Frozen Qwen2.5-1.5B-Instruct base revision.
- Frozen V3 step-235 LoRA adapter.
- Original research dependencies and directory layout.
- CUDA, Transformers, PEFT and BitsAndBytes for native inference.
- Scikit-learn, SciPy, NumPy and Joblib for the classical baseline.

The historical scripts retain their original filesystem assumptions.
For exact reproduction, use the original D2C research environment,
copy the scripts into fresh external experiment directories, and
preserve their filenames and required protocol dependencies.

Do not execute them directly in the public repository expecting
the excluded model weights or historical datasets to be available.

The published aggregate results contain no raw validation prompts
or private historical dataset files.

The controlled ablation evaluated 300 predictions plus two warmups.
The classical baseline fitted 1,878 training examples and evaluated
150 development validation examples.

Neither experiment reopened the frozen historical test split.

These scripts are distinct from the 715-test standalone EdgeBench
qualification. Their original experiment outputs were imported;
fresh standalone model inference was not performed.
