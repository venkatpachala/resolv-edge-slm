"""Mock-only tool invocation; original result normalization and error classification."""
from __future__ import annotations
from typing import Any, Dict
_RETRYABLE = {"timeout", "rate_limit", "unavailable", "temporarily_unavailable", "429", "503"}
_AUTH_ERRORS = {"unauthorized", "forbidden", "auth", "authentication", "not_authenticated"}


def invoke_tool(registry, name, params, **context):
    from resolv_edge.execution.infrastructure import current_tools_mode
    current_tools_mode()
    if name != "shopify_get_order":
        raise ValueError("Only the synthetic tracking read is available")
    tool = _lookup(registry, name)
    if not callable(tool):
        raise ValueError("A callable mock tool registry is required")
    try:
        raw = tool(params)
    except Exception as exc:
        return {"status":"error", "error":str(exc), "error_code":getattr(exc,"code",None) or "tool_exception", "retryable":bool(getattr(exc,"retryable",False))}
    return _normalize(raw)

def is_retryable(result: Dict[str, Any]) -> bool:
    if result.get("retryable") is True:
        return True
    code = str(result.get("error_code") or "").lower()
    return code in _RETRYABLE

def is_auth_error(result: Dict[str, Any]) -> bool:
    code = str(result.get("error_code") or "").lower()
    if code in _AUTH_ERRORS:
        return True
    text = str(result.get("error") or result.get("error_message") or "").lower()
    return "unauthorized" in text or "forbidden" in text

def _lookup(registry: Any, name: str) -> Any:
    if registry is None:
        return None
    getter = getattr(registry, "get", None)
    if callable(getter):
        return getter(name)
    if isinstance(registry, dict):
        return registry.get(name)
    return None

def _normalize(raw: Any) -> Dict[str, Any]:
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump()
    elif hasattr(raw, "dict"):
        raw = raw.dict()
    if not isinstance(raw, dict):
        return {"status": "success", "data": {"value": raw}}
    result = dict(raw)
    if "status" not in result:
        result["status"] = "success" if result.get("success", True) else "error"
    if result.get("error") is None and result.get("error_message"):
        result["error"] = result["error_message"]
    return result
