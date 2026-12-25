# Standalone extraction

The extraction source is D2C branch `feat/edge-serving`, commit `83e5026` (full SHA in `results/provenance.json`). It includes the contracts, context validation, deterministic routing, all data scripts, QLoRA implementation, serving code, benchmark scripts, and source contract/validation tests. The local unfinished guardrail benchmark is retained separately under `evaluation/experimental/`.

`resolv_edge/contracts.py`, `validation.py`, and `routing.py` retain their package names. Former `resolv_edge.data.*`, `resolv_edge.training.*`, and `resolv_edge.serving.*` commands now live under top-level `data.*`, `training.*`, and `serving.*`; benchmark, analysis, and operational-audit commands live under `evaluation.*`. All internal imports and subprocess module references were updated. Runtime artifact paths intentionally remain `artifacts/resolv-edge/` so original run configurations can be compared without rewriting historical evidence.

Corrections made for reproduction:

- The v1 builder referenced nonexistent `args.allow_human_reviewed`; it now uses its declared `--allow-synthetic-draft` flag, checks the matching status, and records `synthetic_draft_allowed`.
- Generators now label newly generated records `synthetic_draft` instead of claiming human review. Original bundled result metadata are unchanged.
- Adapter evaluation accepts `--dataset-version`, allowing v2 evaluation directly without Python module-global overrides.
- Added packaging metadata, local llama.cpp wrappers, result integrity checks, generated tables, and reproduction documentation.
- Updated stale validation-test expectations to the committed validator's requirement for a known active intent, and added regression checks for draft admission, advisory routing, and result/table integrity. The validator's behavior was preserved.

The repository does not include unrelated D2C backend/UI modules. Source tests in the current partial checkout were empty and were not substituted for the complete committed contract/validation tests. The missing guardrail policy was not reconstructed. No model weights, data redistribution rights, or project license are inferred by this extraction; select an appropriate code license and audit upstream data/model terms before public publication.

## Extraction validation

Validated on 2026-12-25:

- All 28 tests passed using the existing Python 3.12 environment and again after installing `.[test]` into this repository's separate virtual environment (Python 3.14.7).
- Editable packaging built successfully, without dependencies on the D2C application.
- All 77 historical JSON hashes and the generated README/CSV/Markdown tables passed `python -m evaluation.summarize_results --check`.
- Python source compilation, shell syntax, and local documentation links passed. Internal import checks found only the documented missing experimental guardrail policy.

Training, export, GPU inference, and paid API benchmarks were not rerun during extraction. The original hardware measurements are preserved results, not measurements of the standalone packaging environment. Full experiment reproduction should use the documented Python 3.12/CUDA environment and authorized inputs.
