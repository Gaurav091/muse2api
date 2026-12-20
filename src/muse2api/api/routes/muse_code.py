"""DRAFT: Muse Code model catalog route.

Target path in muse2api: src/muse2api/api/routes/muse_code.py
Register in src/muse2api/api/routes/__init__.py build_router().

Schema basis (see PLAN.md Sources):
- Envelope + metadata["muse-code"] shape: CLIProxyAPI musecode types,
  SDK fake-provider catalog accepted by Muse Code 1.3.0. VERIFIED shape.
- Flat row fields (model_id/provider_id/profile_id/display_label/
  visibility/display_order/is_default/context_limit/output_limit):
  pproxy report + Meta settings model_catalog rows. ASSUMED hedge;
  delete if 1.4.20 serde rejects unknown fields (normally ignored).
- Limits/release dates: ASSUMED placeholders, tune after live capture.
"""

import time
from typing import Any

from fastapi import APIRouter, Depends

from ...core.models import DEFAULT_BY_KIND, MODELS
from ..deps import require_api_key

router = APIRouter(tags=["muse-code"], dependencies=[Depends(require_api_key)])

_CREATED = int(time.time())

# ASSUMED: web upstream real limits unknown. Conservative on purpose.
_CONTEXT_LIMIT = 262_144
_OUTPUT_LIMIT = 16_384
_RELEASE_DATE = "2026-01-01"  # ASSUMED placeholder


def _row(model_id: str, description: str, order: int, is_default: bool) -> dict[str, Any]:
    label = description or model_id
    return {
        # --- verified envelope fields ---
        "id": model_id,
        "object": "model",
        "created": _CREATED,
        "owned_by": "muse",
        "metadata": {
            "muse-code": {
                "name": label,
                "family": "muse-spark",
                "release_date": _RELEASE_DATE,
                "is_hidden": False,
                "attachment": True,
                "reasoning": True,
                "temperature": False,
                "tool_call": True,
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": _CONTEXT_LIMIT, "output": _OUTPUT_LIMIT},
                "options": {"reasoningEffort": "high"},
                "variants": {
                    tier: {"reasoningEffort": tier}
                    for tier in ("minimal", "low", "medium", "high", "xhigh")
                },
                "description": description or None,
            }
        },
        # --- ASSUMED flat hedge fields (pproxy / settings rows) ---
        "model_id": model_id,
        "provider_id": "meta",
        "profile_id": "tbh",
        "display_label": label,
        "visibility": "visible",
        "release_date": _RELEASE_DATE,
        "display_order": order,
        "is_default": is_default,
        "context_limit": _CONTEXT_LIMIT,
        "output_limit": _OUTPUT_LIMIT,
    }


def build_catalog() -> dict[str, Any]:
    default_id = DEFAULT_BY_KIND["chat"]
    rows = [
        _row(spec.id, spec.description, order, spec.id == default_id)
        for order, spec in enumerate(MODELS.values())
        if spec.kind == "chat"
    ]
    # Invariants from pproxy report: unique ids, exactly one visible default.
    assert len({r["id"] for r in rows}) == len(rows)
    assert sum(1 for r in rows if r["is_default"]) == 1
    return {"object": "list", "data": rows}


@router.get("/muse-code/models")
@router.get("/v1/muse-code/models")
async def muse_code_models() -> dict[str, Any]:
    return build_catalog()
