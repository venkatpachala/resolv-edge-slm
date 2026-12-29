"""Synthetic resource factory, replacing the product memory and conversation service."""
from types import SimpleNamespace
from uuid import uuid4
from resolv_edge.execution.database import SessionLocal
from resolv_edge.execution.models import SessionRow, CaseRow


class MemoryService:
    def create_session(self, *, customer_id, tenant_id):
        session_id = uuid4().hex
        with SessionLocal() as db:
            db.add(SessionRow(session_id=session_id, tenant_id=tenant_id, customer_id=customer_id))
            db.commit()
        return SimpleNamespace(session_id=session_id)

    def create_case(self, *, session_id, customer_id, tenant_id, order_id, issue_type):
        case_id = uuid4().hex
        with SessionLocal() as db:
            db.add(CaseRow(case_id=case_id, session_id=session_id, tenant_id=tenant_id,
                           customer_id=customer_id, order_id=order_id, issue_type=issue_type))
            db.commit()
        return SimpleNamespace(case_id=case_id)
