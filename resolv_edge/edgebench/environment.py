
"""Standalone synthetic environment for EdgeBench.

Creates isolated tenants, sessions, and cases
without relying on pytest fixtures.

All execution must remain inside the configured
research SQLite database.
"""

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from resolv_edge.execution.infrastructure import automation_enabled

from resolv_edge.execution.models import PlatformTenantRow
from resolv_edge.execution.database import SessionLocal, init_db

from resolv_edge.execution.memory import MemoryService

from resolv_edge.edgebench.contracts import Scenario

from resolv_edge.edgebench.runner import (
    require_isolated_runtime,
)


@dataclass
class ResearchWorld:
    """Resources belonging to one synthetic scenario."""

    tenant_id: str

    customer_id: str

    session: Any

    case: Any

    def as_runner_input(self) -> dict[str, Any]:
        """Return the existing runner's input structure."""

        return {
            "tenant_id": self.tenant_id,
            "customer_id": self.customer_id,
            "session": self.session,
            "case": self.case,
        }

    def configure_tracking(
        self,
        enabled: bool,
    ) -> None:
        """Persist the scenario's tracking capability."""

        require_isolated_runtime()

        if type(enabled) is not bool:
            raise TypeError(
                "Capability state must be a boolean"
            )

        with SessionLocal() as db:

            row = db.get(
                PlatformTenantRow,
                self.tenant_id,
            )

            if row is None:
                raise RuntimeError(
                    "Research tenant does not exist"
                )

            config = dict(
                row.config_json or {}
            )

            automations = dict(
                config.get("automations") or {}
            )

            automations["order_status"] = enabled

            config["automations"] = automations

            row.config_json = config

            db.commit()

        actual = automation_enabled(
            self.tenant_id,
            "order_status",
        )

        if actual is not enabled:
            raise RuntimeError(
                "Persisted capability mismatch"
            )


def initialize_environment() -> None:
    """Initialize only the guarded research database."""

    require_isolated_runtime()

    init_db()


def create_world(
    scenario: Scenario,
    *,
    issue_type: str = "track",
) -> ResearchWorld:
    """Create fresh synthetic resources for one case."""

    require_isolated_runtime()

    if issue_type not in {"track", "cancel"}:
        raise ValueError("Unsupported research case type")

    tenant_id = "eb" + uuid4().hex[:16]

    customer_id = "ebcust" + uuid4().hex[:16]

    # New synthetic tenant for every scenario.
    # No production tenant is reused.

    with SessionLocal() as db:

        if db.get(
            PlatformTenantRow,
            tenant_id,
        ) is not None:
            raise RuntimeError(
                "Synthetic tenant collision"
            )

        db.add(
            PlatformTenantRow(
                tenant_id=tenant_id,
                name="EdgeBench Synthetic Tenant",
                config_json={
                    "automations": {
                        "order_status": False,
                    }
                },
            )
        )

        db.commit()

    memory = MemoryService()

    session = memory.create_session(
        customer_id=customer_id,
        tenant_id=tenant_id,
    )

    # Use the observable conversation state.
    # Do not populate the case from oracle answers
    # or expected execution results.

    existing_reference = (
        scenario.observation.state.active_order_id
        or ""
    )

    case = memory.create_case(
        session_id=session.session_id,
        customer_id=customer_id,
        tenant_id=tenant_id,
        order_id=existing_reference,
        issue_type=issue_type,
    )

    return ResearchWorld(
        tenant_id=tenant_id,
        customer_id=customer_id,
        session=session,
        case=case,
    )
