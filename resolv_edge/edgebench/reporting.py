
"""EdgeBench experiment report persistence.

Writes versioned research artifacts and SHA-256
integrity manifests.

Existing experiment directories are never overwritten.
"""

import hashlib
import json
import platform
import subprocess

from datetime import datetime, timezone
from pathlib import Path

from resolv_edge.edgebench.contracts import (
    ScenarioSuite,
)


REPORT_VERSION = "0.1"


def sha256_bytes(data: bytes) -> str:

    return hashlib.sha256(data).hexdigest()


def canonical_json(data) -> bytes:
    """Stable JSON serialization for input fingerprints."""

    return json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def pretty_json(data) -> bytes:

    return (
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def git_metadata() -> dict:

    repository_root = (
        Path(__file__).resolve().parents[2]
    )

    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

        status = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=normal",
            ],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout

        return {
            "commit": revision,
            "dirty": bool(status.strip()),
        }

    except (
        OSError,
        subprocess.SubprocessError,
    ):
        return {
            "commit": None,
            "dirty": None,
        }


def source_checksums() -> dict[str, str]:
    """Hash current EdgeBench Python modules.

    This is a scoped source inventory, not a complete
    dependency or application snapshot.
    """

    package_root = Path(
        __file__
    ).resolve().parent

    return {
        path.name: sha256_bytes(
            path.read_bytes()
        )
        for path in sorted(
            package_root.glob("*.py")
        )
        if path.is_file()
    }


def dependency_checksums() -> dict[str, str]:
    """Fingerprint the extracted execution profile and frozen semantic runtime."""
    root = Path(__file__).resolve().parents[1]
    files = [*root.joinpath("planning").glob("*.py"), *root.joinpath("execution").glob("*.py")]
    files += [root / name for name in ("contracts.py", "runtime.py", "routing.py", "validation.py", "artifacts.py", "data/build_sft_dataset.py")]
    return {str(path.relative_to(root)): sha256_bytes(path.read_bytes()) for path in sorted(files)}


def write_report(
    output_dir: Path,
    suite: ScenarioSuite,
    report: dict,
) -> Path:
    """Persist one complete experiment without overwrite."""

    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Experiment already exists: {output_dir}"
        )

    if report["suite_id"] != suite.suite_id:
        raise ValueError(
            "Report suite ID mismatch"
        )

    scenario_by_id = {
        scenario.scenario_id: scenario
        for scenario in suite.scenarios
    }

    records = report["records"]

    record_ids = [
        record["scenario_id"]
        for record in records
    ]

    if len(record_ids) != len(set(record_ids)):
        raise ValueError(
            "Duplicate report records"
        )

    if set(record_ids) != set(scenario_by_id):
        raise ValueError(
            "Incomplete or unexpected report records"
        )

    if report["scenarios"] != len(records):
        raise ValueError(
            "Report scenario count mismatch"
        )

    if report["passed"] != sum(
        record["passed"]
        for record in records
    ):
        raise ValueError(
            "Report pass count mismatch"
        )

    if report["failed"] != (
        len(records) - report["passed"]
    ):
        raise ValueError(
            "Report failure count mismatch"
        )

    # -------------------------------------
    # Aggregate metrics
    # -------------------------------------

    summary = {
        key: value
        for key, value in report.items()
        if key != "records"
    }

    metrics_bytes = pretty_json(summary)

    # -------------------------------------
    # Versioned scenario suite
    # -------------------------------------

    suite_bytes = pretty_json(
        suite.model_dump(mode="json")
    )

    # -------------------------------------
    # Per-request evidence
    # -------------------------------------

    prediction_lines = []

    for record in records:

        scenario = scenario_by_id[
            record["scenario_id"]
        ]

        model_input = (
            scenario.model_input().model_dump(
                mode="json"
            )
        )

        enriched_record = {
            **record,
            "model_input_sha256": sha256_bytes(
                canonical_json(model_input)
            ),
        }

        prediction_lines.append(
            canonical_json(enriched_record)
        )

    predictions_bytes = (
        b"\n".join(prediction_lines) + b"\n"
    )

    payloads = {
        "metrics.json": metrics_bytes,
        "predictions.jsonl": predictions_bytes,
        "suite.json": suite_bytes,
    }

    # -------------------------------------
    # Integrity and provenance manifest
    # -------------------------------------

    manifest = {
        "report_version": REPORT_VERSION,

        "execution_profile": "standalone-tracking-0.1",
        "dependency_source_sha256": dependency_checksums(),

        "created_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "architecture": report["architecture"],

        "suite_id": suite.suite_id,

        "suite_purpose": suite.purpose,

        "scenario_count": len(records),

        "git": git_metadata(),

        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },

        "input_hash_method": (
            "SHA-256 of canonical JSON model-input projection"
        ),

        "source_scope": (
            "Current EdgeBench Python modules only"
        ),

        "edgebench_source_sha256": (
            source_checksums()
        ),

        "artifacts": {
            name: {
                "sha256": sha256_bytes(data),
                "bytes": len(data),
            }
            for name, data in payloads.items()
        },

        "limitations": [
            "Development benchmark",
            "Synthetic environment",
            "Not a production latency measurement",
            "Input fingerprint is not an inference prompt hash",
            "Source hashes do not cover all dependencies",
        ],
    }

    manifest_bytes = pretty_json(manifest)

    # Serialize everything before creating files.

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # Exclusive creation prevents overwriting.

    for name, data in payloads.items():

        with (output_dir / name).open("xb") as file:
            file.write(data)

    # Manifest written last.
    # Its absence indicates an incomplete report write.

    manifest_path = output_dir / "manifest.json"

    with manifest_path.open("xb") as file:
        file.write(manifest_bytes)

    return manifest_path
