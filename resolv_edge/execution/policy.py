"""Fixed identified-auth policy for the synthetic tracking profile only."""
from __future__ import annotations
from typing import Any, List, Optional
from dataclasses import dataclass
from resolv_edge.execution.decisions import PolicyDecision

import re
_AUTH_RANK={"anonymous":0,"identified":1,"verified":2}
_TOKEN_RE=re.compile(r"[^a-z0-9]+")

@dataclass(frozen=True)
class ActionPolicy:
 action: str="order_status"
 policy_id: str="edgebench-tracking"
 policy_version: str="research-0.1"
 min_auth: str="identified"
 auto_max: float | None=None

def normalize_token(value: Any) -> str:
    """Lowercase identifier. Spaces and hyphens become a single underscore."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = _TOKEN_RE.sub("_", text).strip("_")
    return text

def auth_rank(level: Any) -> int:
    """Rank of a caller. Unknown levels rank below anonymous."""
    return _AUTH_RANK.get(normalize_token(level), -1)

def required_auth_rank(level: Any) -> int:
    """Rank a policy demands. An unknown requirement fails closed."""
    token = normalize_token(level)
    if token not in _AUTH_RANK:
        return 99
    return _AUTH_RANK[token]

def auth_satisfies(actual: Any, required: Any) -> bool:
    """True only when the caller meets or exceeds the required level."""
    return auth_rank(actual) >= required_auth_rank(required)

class _Draft:
    def __init__(self, spec: ActionPolicy):
        self.allowed = False
        self.requires_approval = False
        self.requires_strong_auth = False
        self.requires_inputs: List[str] = []
        self.max_amount: Optional[float] = spec.auto_max if spec.action == "refund" else None
        self.reasons: List[str] = []
        self.policy_id = spec.policy_id
        self.policy_version = spec.policy_version
        self.deny_code: Optional[str] = None

    def add_reason(self, code: str) -> None:
        if code not in self.reasons:
            self.reasons.append(code)

    def add_input(self, name: str) -> None:
        if name not in self.requires_inputs:
            self.requires_inputs.append(name)

    def freeze(self) -> PolicyDecision:
        return PolicyDecision(
            allowed=self.allowed,
            requires_approval=self.requires_approval,
            requires_strong_auth=self.requires_strong_auth,
            requires_inputs=list(self.requires_inputs),
            max_amount=self.max_amount,
            reasons=list(self.reasons),
            policy_id=self.policy_id,
            policy_version=self.policy_version,
            deny_code=self.deny_code,  # type: ignore[arg-type]
        )

def _order_status(spec: ActionPolicy, auth_level: str) -> PolicyDecision:
    """Knowledge may continue. A tool fetch still needs the auth ladder."""
    draft = _Draft(spec)
    draft.allowed = True
    draft.max_amount = None
    if auth_satisfies(auth_level, spec.min_auth):
        draft.add_reason("auth_ok")
    else:
        draft.requires_strong_auth = True
        draft.add_reason("tool_requires_auth")
    return draft.freeze()

def evaluate(tenant_id, action, *, auth_level="anonymous", slots=None):
    if action != "order_status":
        raise ValueError("Research policy supports order_status only")
    return _order_status(ActionPolicy(), auth_level)
