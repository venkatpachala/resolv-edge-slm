"""Research-only capability, mode, registry and outbox adapters. No live services."""
import os
import uuid
from typing import List
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from resolv_edge.execution.database import SessionLocal
from resolv_edge.execution.models import PlatformTenantRow, CaseRow, OutboxRow

# A registry must always be supplied by the caller; there is no default provider.
TOOL_REGISTRY = {}


def current_tools_mode():
    if os.environ.get("TOOLS_MODE") != "mock":
        raise RuntimeError("Only mock tools are available")
    return "mock"


def force_tools_mode(mode):
    if mode != "mock":
        raise RuntimeError("Live tools are unavailable in the research profile")
    current_tools_mode()
    return None


def reset_tools_mode(token):
    current_tools_mode()


def production():
    # Never authorize production branches in the extracted runner.
    return False


def tenant_tools_live(*args, **kwargs):
    return False


def verified_order(*args, **kwargs):
    raise RuntimeError("Production ownership verification is not distributed")


def automation_enabled(tenant, action):
    current_tools_mode()
    if action not in {"order_status", "cancel"}:
        return False
    with SessionLocal() as db:
        row = db.get(PlatformTenantRow, tenant)
        configured = (row.config_json or {}).get("automations", {}) if row else {}
    return configured.get(action) is True


def case_auth(case_id: str, session_factory=SessionLocal) -> tuple[str, List[str], bool]:
    """Server auth for a case. checked is true after a public ownership attempt."""
    with session_factory() as db:
        case = db.get(CaseRow, case_id)
        if case is None:
            return "anonymous", [], False
        summary = dict(case.tool_results_summary or {})
        orders = [str(item) for item in (summary.get("verified_order_ids") or [])]
        checked = bool(summary.get("ownership_checked"))
        level = str(case.auth_level or "anonymous")
        from resolv_edge.execution.infrastructure import current_tools_mode
        if current_tools_mode() == "live":
            from resolv_edge.execution.infrastructure import verified_order
            orders = [order for order in orders if verified_order(case_id, order)]
            if not orders and level == "verified":
                level = "identified"
        return level, orders, checked


def enqueue(db, *, tenant_id: str, key: str, kind: str, payload: dict) -> None:
    if db.execute(select(OutboxRow.id).where(OutboxRow.dedup_key == key)).scalar_one_or_none():
        return
    # A nested transaction contains a simultaneous unique-key race.
    try:
        with db.begin_nested():
            db.add(OutboxRow(id=uuid.uuid4().hex, tenant_id=tenant_id, dedup_key=key,
                             kind=kind, payload_json=payload))
            db.flush()
    except IntegrityError:
        pass
