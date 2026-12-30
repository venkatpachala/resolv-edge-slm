# Data preparation and annotation

Historical V1/V2 workflows below use scripts and ignored runtime datasets under `artifacts/resolv-edge/data/`. The separately reviewed [V3 synthetic additions and author-review evidence](v3/README.md) are now distributed in `data/v3/`. Raw historical training, validation and test splits are not distributed here.

The public candidate source is `bitext/Bitext-customer-support-llm-chatbot-training-dataset`, revision `430d1a89bd93bd1fa23c16f29dd53e73f0087443`. `prepare_candidates.py` samples 40 records from each of ten source intents using seed 42. Its suggested labels require review; inspect the source dataset's terms before reuse.

Run from the repository root after installing the experiment dependencies:

```bash
python -m data.inspect_dataset
python -m data.prepare_candidates
python -m data.generate_contextual
python -m data.generate_evaluation
python -m data.generate_targeted_v2
python -m data.generate_reliability_v2
```

To build v1, supply `public_annotated.csv` with 400 reviewed records, plus `contextual_train_draft.jsonl` (600), `validation_draft.jsonl` (150), and `test_draft.jsonl` (200). `prepare_candidates.py` supplies candidates, not a completed annotation file. `public_rows()` in `build_sft_dataset.py` specifies its CSV fields. `validate_annotations.py` validates the public annotation schema. The generators define the contextual schemas and target labels.

```bash
python -m data.validate_annotations
python -m data.build_sft_dataset --allow-synthetic-draft
```

The explicit draft flag permits exploratory use of generated annotations. Without it, qualify the contextual/evaluation annotations through actual review. Newly generated records are marked `synthetic_draft`; generation does not constitute human review.

For v2, review and correct `targeted_v2_a_review.csv` and `targeted_v2_b_review.csv` against their generated drafts, recording `human_reviewed` only after review. The builder consumes review-sheet target fields and checks input provenance. It adds 400 records to the v1 training split and preserves validation/test files:

```bash
python -m data.build_sft_v2
# Exploratory alternative, if the targeted sheets remain drafts:
# python -m data.build_sft_v2 --allow-targeted-draft
```

The original v2 manifest records 1,400 train, 150 validation, and 200 test examples: 800 training labels marked human-reviewed and 600 marked synthetic drafts; validation/test are marked synthetic drafts. Historical generators could stamp generated records as `human_reviewed`. These metadata alone do not independently establish review quality. The standalone extraction corrects generator statuses and the broken v1 draft flag. Consequently, regenerated manifests may differ from the historical hashes even with the same message content. Exact reproduction requires the original authorized files and hashes in `results/data/`; raw data is not included here.

Builders check schema/context validity, duplicates, and split provenance. These checks do not establish semantic independence or rule out template-level overlap.
