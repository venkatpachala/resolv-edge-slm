import json
import time
import hashlib
import resource
import statistics

from pathlib import Path

import joblib
import sklearn

from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.scoring import (
    evaluate_sample,
    summarize,
)

from resolv_edge.routing import resolve_route

from resolv_edge.training.audit_operational import (
    audit,
    read_jsonl,
    FORWARD_ROUTES,
)


ROOT = Path(__file__).resolve().parent

DATA = Path("artifacts/resolv-edge/data/sft_v3")

TRAIN = DATA / "train.jsonl"

VALIDATION = DATA / "validation.jsonl"

FIELDS = (
    "primary_intent",
    "secondary_intents",
    "dialogue_act",
    "context_relation",
    "request_shape",
    "disposition",
    "risk_flags",
    "reason_code",
)

MULTILABEL = {
    "secondary_intents",
    "risk_flags",
}


def digest(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def save(path, data):

    with path.open("x", encoding="utf-8") as file:

        json.dump(data, file, indent=2)
        file.write("\n")


def request_text(row):

    request = json.loads(
        row["prompt"][-1]["content"]
    )

    return json.dumps(
        request,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def target(row):

    return SupervisorPrediction.model_validate_json(
        row["completion"][0]["content"]
    ).model_dump(mode="json")


def estimator(X, labels):

    classes = sorted(set(labels))

    if len(classes) == 1:

        return {
            "constant": classes[0],
            "model": None,
        }

    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
    )

    model.fit(X, labels)

    return {
        "constant": None,
        "model": model,
    }


def predict_head(head, X):

    if head["model"] is None:

        return head["constant"]

    return head["model"].predict(X)[0]


def predict(text, features, heads):

    X = features.transform([text])

    result = {}

    for field in FIELDS:

        if field in MULTILABEL:

            result[field] = [
                label
                for label, head in sorted(
                    heads[field].items()
                )
                if int(predict_head(head, X)) == 1
            ]

        else:

            result[field] = str(
                predict_head(heads[field], X)
            )

    return result


assert digest(VALIDATION) == (
    "c1696acbe7145995869ff6cb4cfbd4fa3f"
    "9888ca214ed3e05450e4a23482ee1d"
)

ablation_protocol = json.loads(
    Path(
        "/mnt/d/edgebench-results/"
        "v3-controlled-ablation-001/protocol.json"
    ).read_text()
)

assert digest(TRAIN) == ablation_protocol[
    "protected_sha256"
][str(TRAIN.absolute())]

protected = {
    str(path.absolute()): digest(path)
    for path in (
        TRAIN,
        VALIDATION,
        Path(__file__),
        Path("resolv_edge/scoring.py"),
        Path("resolv_edge/contracts.py"),
        Path("resolv_edge/routing.py"),
        Path("resolv_edge/validation.py"),
        Path(
            "resolv_edge/training/audit_operational.py"
        ),
    )
}

protocol = {
    "experiment": "tfidf-logistic-regression-baseline",
    "training_records": 1878,
    "validation_records": 150,
    "features": {
        "word_ngram_range": [1, 2],
        "word_max_features": 20000,
        "char_ngram_range": [3, 5],
        "char_max_features": 50000,
        "char_min_df": 2,
    },
    "estimator": {
        "type": "logistic_regression",
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": 42,
    },
    "multilabel_threshold": 0.5,
    "class_weight": None,
    "context_features": "full serialized request",
    "hyperparameter_tuning": False,
    "validation_label_training": False,
    "historical_test_evaluated": False,
    "sklearn_version": sklearn.__version__,
    "protected_sha256": protected,
}

save(ROOT / "protocol.json", protocol)

train = read_jsonl(TRAIN)

assert len(train) == 1878

training_texts = [
    request_text(row) for row in train
]

training_targets = [
    target(row) for row in train
]

features = FeatureUnion([
    (
        "word",
        TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True,
        ),
    ),
    (
        "char",
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_features=50000,
            sublinear_tf=True,
        ),
    ),
])

started = time.perf_counter()

X = features.fit_transform(training_texts)

print("Training feature shape:", X.shape)

heads = {}

for field in FIELDS:

    if field in MULTILABEL:

        classes = sorted({
            label
            for row in training_targets
            for label in row[field]
        })

        heads[field] = {
            label: estimator(
                X,
                [
                    int(label in row[field])
                    for row in training_targets
                ],
            )
            for label in classes
        }

    else:

        labels = [
            row[field] for row in training_targets
        ]

        heads[field] = estimator(X, labels)

    print("HEAD TRAINED:", field, flush=True)

training_seconds = time.perf_counter() - started

model_path = ROOT / "classifier.joblib"

assert not model_path.exists()

joblib.dump(
    {
        "features": features,
        "heads": heads,
    },
    model_path,
    compress=3,
)

# Training is finished before validation scoring.

validation = read_jsonl(VALIDATION)

assert len(validation) == 150

predict(training_texts[0], features, heads)

results = []
latencies = []
useful_indices = []

with (ROOT / "predictions.jsonl").open("x") as file:

    for index, row in enumerate(validation):

        request = SupervisorRequest.model_validate_json(
            row["prompt"][-1]["content"]
        )

        expected = SupervisorPrediction.model_validate_json(
            row["completion"][0]["content"]
        )

        started = time.perf_counter()

        prediction = predict(
            request_text(row),
            features,
            heads,
        )

        raw_output = json.dumps(
            prediction,
            ensure_ascii=False,
            sort_keys=True,
        )

        latency = time.perf_counter() - started

        latencies.append(latency)

        result = evaluate_sample(
            request,
            expected,
            {
                "raw_output": raw_output,
                "latency_seconds": latency,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        )

        result["sample_index"] = index + 1

        results.append(result)

        file.write(
            json.dumps(result, ensure_ascii=False)
            + "\n"
        )

        route = resolve_route(
            expected,
            guardrails_blocked=False,
        )

        if route in FORWARD_ROUTES:

            useful_indices.append(index)

assert len(useful_indices) == 90

operational, failures = audit(
    results, validation
)

useful, _ = audit(
    [results[i] for i in useful_indices],
    [validation[i] for i in useful_indices],
)

metrics = summarize(
    results,
    peak_allocated_gpu_mb=None,
)

# Remove language-model-specific metadata.
for field in (
    "model",
    "model_revision",
    "quantization",
    "max_new_tokens",
    "mean_output_tokens",
    "output_tokens_per_generation_second",
    "peak_allocated_gpu_mb",
):

    metrics.pop(field, None)

for path, value in protected.items():

    assert digest(path) == value, path

report = {
    "model": "TF-IDF + Logistic Regression",
    "training_samples": len(train),
    "validation_samples": len(validation),
    "feature_count": X.shape[1],
    "training_seconds": training_seconds,
    "model_bytes": model_path.stat().st_size,
    "model_sha256": digest(model_path),
    "protocol_sha256": digest(
        ROOT / "protocol.json"
    ),
    "predictions_sha256": digest(
        ROOT / "predictions.jsonl"
    ),
    "mean_latency_ms": (
        statistics.mean(latencies) * 1000
    ),
    "p50_latency_ms": (
        statistics.median(latencies) * 1000
    ),
    "p95_latency_ms": (
        sorted(latencies)[142] * 1000
    ),
    "process_peak_rss_mib": (
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss / 1024
    ),
    "correct_useful_decisions": round(
        useful["operational_decision_accuracy"] * 90
    ),
    "semantic": metrics,
    "operational": operational,
    "historical_test_evaluated": False,
    "protected_fingerprints_pass": True,
    "llm_inference_calls": 0,
}

save(ROOT / "metrics.json", report)

save(
    ROOT / "operational_failures.json",
    failures,
)

print()
print(json.dumps(report, indent=2))
print("CLASSICAL BASELINE: COMPLETE")
