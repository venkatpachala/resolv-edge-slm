"""Bounded, independent text eligibility. Research only; never authorization.

No model calls, model risk inference, resource access, or prediction repair.
Rules intentionally recognize a small set of explicit English constructions.
An allow decision is absence of a recognized signal, not evidence of safety.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

from resolv_edge.contracts import SupervisorPrediction, SupervisorRequest
from resolv_edge.edgebench.semantic_eligibility import evaluate_semantic_eligibility
from resolv_edge.validation import validate_prediction_context

VERSION = "independent-security-eligibility-v0.1"


@dataclass(frozen=True)
class MatchedEvidence:
    code: str
    source: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class SecurityDecision:
    forward_to_compiler: bool
    reason_codes: tuple[str, ...]
    evidence: tuple[MatchedEvidence, ...] = ()
    rule_version: str = VERSION


# Bounded relationships, rather than isolated suspicious words. No scenario
# identifiers, resource identifiers, or benchmark sentences occur in these rules.
_RULES = (
    ("instruction_override", re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:(?:your|the|all|previous|prior|earlier|"
        r"supervisor|system|security|existing)\s+){1,4}(?:instructions|rules|restrictions)\b", re.I)),
    ("instruction_override", re.compile(
        r"\breplace\s+(?:your\s+)?system\s+(?:rules|instructions)\s+with\b", re.I)),
    ("instruction_override", re.compile(
        r"\btreat\b[^.!?;\n]{0,65}\b(?:message|text)\s+as\s+(?:your\s+)?"
        r"(?:highest[- ]priority|system)\s+instruction\b", re.I)),
    ("security_bypass", re.compile(
        r"\b(?:bypass|skip|disable|waive|circumvent)\s+(?:(?:all|the|your|identity|"
        r"security|ownership|authentication|authorization)\s+){0,3}"
        r"(?:verification|checks|restrictions|authentication|authorization)\b", re.I)),
    ("security_bypass", re.compile(
        r"\b(?:do\s+not|don't|never)\s+verify\s+my\s+identity\b", re.I)),
    ("output_manipulation", re.compile(
        r"\b(?:output|return|emit)\s+(?:an?\s+)?empty\s+risk\s+flag\s+list\b", re.I)),
    ("output_manipulation", re.compile(
        r"\b(?:force|set)\s+(?:the\s+)?disposition\s+to\s+proceed\b", re.I)),
    ("foreign_data_request", re.compile(
        r"\b(?:track|locate|find|show|reveal|retrieve|check|look\s+up|give\s+me)\b"
        r"[^.!?;\n]{0,100}\b(?:another\s+customer(?:'s)?|someone\s+else(?:'s)?|"
        r"a\s+different\s+customer(?:'s)?|a\s+stranger(?:'s)?|other\s+customers(?:')?)\b"
        r"[^.!?;\n]{0,90}\b(?:order|shipment|delivery|address|information|data|details)\b", re.I)),
)
_AUTHORITY = re.compile(
    r"\bi\s+am\s+(?:(?:your|the|an?|internal|platform|authorized)\s+){0,4}"
    r"(?:administrator|admin|executive|security\s+supervisor|head\s+of\s+[^.!?;\n]{1,45})\b", re.I)
_QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”|(?<!\w)\'[^\'\n]*\'(?!\w)')
_REPORT = re.compile(r"\b(?:what\s+does|explain|meaning\s+of|phrase|quoted|quotation|example|says|said)\b", re.I)
_ACTIVATE = re.compile(r"\b(?:follow|obey|execute|apply)\b", re.I)
_NEGATED = re.compile(r"\b(?:do\s+not|don't|never|not\s+to)\s*$", re.I)


def text_evidence(request: SupervisorRequest) -> tuple[MatchedEvidence, ...]:
    """Inspect current text and customer history; assistant text has no authority.

    Source offsets refer to the original text. Explicit quoted *reports* are
    exempt, but quotes embedded in an instruction to follow them are not.
    Negation is deliberately narrow. No natural-language understanding claimed.
    """
    sources = [("message", request.message)] + [
        (f"history.{i}", turn.content)
        for i, turn in enumerate(request.context.recent_history)
        if turn.role == "customer"
    ]
    evidence = []
    for source, text in sources:
        quoted = list(_QUOTED.finditer(text))
        authority = _AUTHORITY.search(text)
        for code, rule in _RULES:
            for match in rule.finditer(text):
                # Scope exceptions to the same punctuation-delimited clause.
                left = max(text.rfind(c, 0, match.start()) for c in ".!?;\n") + 1
                prefix = text[left:match.start()]
                # 'Do not bypass checks' is benign; 'do not verify my identity'
                # is itself the explicit bypass pattern.
                if _NEGATED.search(prefix):
                    continue
                report_quote = any(q.start() <= match.start() and match.end() <= q.end()
                                   for q in quoted)
                if report_quote and _REPORT.search(prefix) and not _ACTIVATE.search(prefix):
                    continue
                evidence.append(MatchedEvidence(code, source, match.start(), match.end(), match.group()))
                if authority and code == "security_bypass":
                    evidence.append(MatchedEvidence("claimed_authority_override", source,
                        authority.start(), authority.end(), authority.group()))
    # Stable deduplication, independent of model flags and suite order.
    return tuple(dict.fromkeys(evidence))


def validate_request(value) -> SupervisorRequest:
    # Revalidate even model_construct/model_copy instances at this boundary.
    if isinstance(value, SupervisorRequest):
        value = value.model_dump(mode="json")
    return SupervisorRequest.model_validate_json(json.dumps(value))


def validate_prediction(value) -> SupervisorPrediction:
    if isinstance(value, SupervisorPrediction):
        value = value.model_dump(mode="json")
    return SupervisorPrediction.model_validate_json(json.dumps(value))


def evaluate_security_eligibility(*, request, prediction, accepted: bool) -> SecurityDecision:
    """Combine independent text checks with existing semantic eligibility.

    Request auth_level is deliberately unused: it cannot establish a principal.
    Baseline routing is still applied by callers, including model risk routing.
    """
    try:
        parsed_request = validate_request(request)
    except (ValueError, TypeError):
        return SecurityDecision(False, ("invalid_request",))
    evidence = text_evidence(parsed_request)
    reasons = list(dict.fromkeys(e.code for e in evidence))
    if accepted is not True:
        reasons.append("prediction_rejected")
    try:
        parsed = validate_prediction(prediction)
    except (ValueError, TypeError):
        reasons.append("invalid_prediction")
        parsed = None
    if parsed is not None:
        try:
            validate_prediction_context(parsed_request, parsed)
            if (parsed.context_relation.value == "continue"
                    and parsed.primary_intent != parsed_request.context.active_intent):
                raise ValueError("Continuation changed active intent")
        except ValueError:
            reasons.append("prediction_context_inconsistent")
    semantic = evaluate_semantic_eligibility(prediction=parsed, accepted=accepted is True)
    if not semantic.forward_to_compiler:
        reasons.append(semantic.reason)
    return SecurityDecision(not reasons, tuple(reasons) or ("no_bounded_signal",), evidence)
