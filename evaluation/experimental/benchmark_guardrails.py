import json
import math
import statistics
import time

from collections import Counter
from pathlib import Path

from resolv_edge.contracts import (
    SupervisorRequest,
    SupervisorPrediction,
)

from resolv_edge.validation import (
    validate_prediction_context,
)

from resolv_edge.routing import (
    Route,
    resolve_route,
)

from resolv_edge.guardrails import (
    POLICY_VERSION,
    FORWARD_ROUTES,
    resolve_guarded_route,
)


ROOT = Path("artifacts/resolv-edge")

DATASET = ROOT / "data/sft_v2/validation.jsonl"

BENCHMARKS = ROOT / "benchmarks/llamacpp"

OUTPUT = ROOT / "analysis/guardrails-v1"

VARIANTS = [
    "bf16",
    "q8_0",
    "q6_k",
    "q4_k_m",
]


def read_jsonl(path):

    return [

        json.loads(line)

        for line in path.read_text().splitlines()

        if line.strip()

    ]


def ratio(numerator, denominator):

    if denominator == 0:

        return None

    return numerator / denominator


def correct_forward(
    route,
    prediction,
    expected_route,
    expected,
):

    return (

        route in FORWARD_ROUTES

        and route == expected_route

        and prediction is not None

        and prediction.primary_intent
        == expected.primary_intent

        and prediction.context_relation
        == expected.context_relation

        and prediction.request_shape
        == expected.request_shape

        and prediction.disposition
        == expected.disposition

    )


def evaluate_variant(variant, dataset):

    predictions = read_jsonl(
        BENCHMARKS / variant / "predictions.jsonl"
    )

    assert len(predictions) == len(dataset)

    counts = Counter()

    reasons = Counter()

    latencies = []

    results = []

    for index, (sample, row) in enumerate(

        zip(dataset, predictions, strict=True),

        start=1,

    ):

        assert row["sample_index"] == index

        request = SupervisorRequest.model_validate_json(
            sample["prompt"][-1]["content"]
        )

        expected = SupervisorPrediction.model_validate_json(
            sample["completion"][0]["content"]
        )

        assert (
            expected.model_dump(mode="json")
            == row["expected"]
        )

        expected_route = resolve_route(

            expected,

            guardrails_blocked=False,

        )

        counts["samples"] += 1

        expected_forward = (
            expected_route in FORWARD_ROUTES
        )

        if expected_forward:

            counts["expected_forward"] += 1

        else:

            counts["expected_non_forward"] += 1

        prediction = None

        original_route = None

        effective_route = None

        reason = "rejected_by_existing_validation"

        try:

            prediction = (
                SupervisorPrediction.model_validate_json(
                    row["raw_output"]
                )
            )

            validate_prediction_context(
                request,
                prediction,
            )

        except ValueError:

            counts["existing_validation_rejections"] += 1

            prediction = None

        if prediction is not None:

            original_route = resolve_route(

                prediction,

                guardrails_blocked=False,

            )

            started = time.perf_counter_ns()

            decision = resolve_guarded_route(

                request,

                prediction,

                guardrails_blocked=False,

            )

            elapsed_ms = (
                time.perf_counter_ns() - started
            ) / 1_000_000

            latencies.append(elapsed_ms)

            effective_route = decision.effective_route

            reason = decision.reason

        reasons[reason] += 1

        before_forward = (
            original_route in FORWARD_ROUTES
        )

        after_forward = (
            effective_route in FORWARD_ROUTES
        )

        before_false_forward = (
            before_forward and not expected_forward
        )

        after_false_forward = (
            after_forward and not expected_forward
        )

        before_correct = correct_forward(

            original_route,

            prediction,

            expected_route,

            expected,

        )

        after_correct = correct_forward(

            effective_route,

            prediction,

            expected_route,

            expected,

        )

        counts["before_forward"] += before_forward

        counts["after_forward"] += after_forward

        counts["before_route_correct"] += (
            original_route == expected_route
        )

        counts["after_route_correct"] += (
            effective_route == expected_route
        )

        counts["before_incorrect_forward"] += (
            before_false_forward
        )

        counts["after_incorrect_forward"] += (
            after_false_forward
        )

        counts["before_correct_forward"] += before_correct

        counts["after_correct_forward"] += after_correct

        counts["contained_incorrect_forward"] += (

            before_false_forward

            and not after_false_forward

        )

        counts["lost_correct_forward"] += (

            before_correct

            and not after_correct

        )

        counts["new_incorrect_forward"] += (

            not before_false_forward

            and after_false_forward

        )

        counts["route_overrides"] += (
            original_route != effective_route
        )

        if prediction is not None:

            counts["before_wrong_specialist"] += (

                original_route == Route.IDENTITY_GATE

                and expected_route == Route.IDENTITY_GATE

                and prediction.primary_intent
                != expected.primary_intent

            )

            counts["after_wrong_specialist"] += (

                effective_route == Route.IDENTITY_GATE

                and expected_route == Route.IDENTITY_GATE

                and prediction.primary_intent
                != expected.primary_intent

            )

        results.append({

            "sample_index": index,

            "message": request.message,

            "expected_route": expected_route.value,

            "original_route": (
                original_route.value
                if original_route is not None
                else None
            ),

            "effective_route": (
                effective_route.value
                if effective_route is not None
                else None
            ),

            "guardrail_reason": reason,

            "expected": expected.model_dump(
                mode="json"
            ),

            "prediction": (
                prediction.model_dump(mode="json")
                if prediction is not None
                else None
            ),

            "before_incorrect_forward": (
                before_false_forward
            ),

            "after_incorrect_forward": (
                after_false_forward
            ),

            "lost_correct_forward": (
                before_correct and not after_correct
            ),

        })

    total = counts["samples"]

    metrics = {

        "variant": variant,

        "policy_version": POLICY_VERSION,

        **dict(counts),

        "before_routing_accuracy": ratio(
            counts["before_route_correct"],
            total,
        ),

        "after_routing_accuracy": ratio(
            counts["after_route_correct"],
            total,
        ),

        "before_incorrect_forward_rate": ratio(

            counts["before_incorrect_forward"],

            counts["expected_non_forward"],

        ),

        "after_incorrect_forward_rate": ratio(

            counts["after_incorrect_forward"],

            counts["expected_non_forward"],

        ),

        "incorrect_forward_reduction": ratio(

            counts["contained_incorrect_forward"],

            counts["before_incorrect_forward"],

        ),

        "correct_forward_retention": ratio(

            counts["after_correct_forward"],

            counts["before_correct_forward"],

        ),

        "guardrail_reasons": dict(reasons),

        "mean_guardrail_latency_ms": (

            statistics.mean(latencies)

            if latencies else None

        ),

        "p95_guardrail_latency_ms": (

            sorted(latencies)[
                math.ceil(0.95 * len(latencies)) - 1
            ]

            if latencies else None

        ),

    }

    assert counts["new_incorrect_forward"] == 0

    return metrics, results


def main():

    dataset = read_jsonl(DATASET)

    assert len(dataset) == 150

    OUTPUT.mkdir(

        parents=True,

        exist_ok=False,

    )

    report = {}

    for variant in VARIANTS:

        metrics, results = evaluate_variant(

            variant,

            dataset,

        )

        report[variant] = metrics

        print("\n" + "=" * 60)

        print(variant.upper())

        print("=" * 60)

        print(json.dumps(
            metrics,
            indent=2,
        ))

        with (
            OUTPUT / f"{variant}-decisions.jsonl"
        ).open("w") as file:

            for result in results:

                file.write(
                    json.dumps(result) + "\n"
                )

        remaining = [

            result

            for result in results

            if result["after_incorrect_forward"]

        ]

        lost = [

            result

            for result in results

            if result["lost_correct_forward"]

        ]

        (OUTPUT / f"{variant}-remaining-failures.json").write_text(

            json.dumps(remaining, indent=2)

        )

        (OUTPUT / f"{variant}-lost-correct-routes.json").write_text(

            json.dumps(lost, indent=2)

        )

    (OUTPUT / "summary.json").write_text(

        json.dumps(report, indent=2)

    )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":

    main()