"""Drive the adapter's REQUIRE_APPROVAL wait with the originating ids.

Core's evaluate response carries neither ``approval_id`` nor the
workflow/run/activity ids, and the approval poll is keyed by those ids, so the
caller that built the event must hand them over. Adapters written against the
older ``handle_approval(self, result)`` signature still work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from openbox_core.adapters.base import adapter_accepts_context

if TYPE_CHECKING:
    from openbox_core.contracts.context import ActivityContext
    from openbox_core.contracts.results import EvaluationResult

__all__ = ["await_approval"]


async def await_approval(
    adapter: Any, result: EvaluationResult, context: ActivityContext | None
) -> None:
    """Return when approved; the adapter raises when rejected or expired."""
    if context is not None and adapter_accepts_context(adapter.handle_approval):
        await adapter.handle_approval(result, context=context)
    else:
        await adapter.handle_approval(result)
