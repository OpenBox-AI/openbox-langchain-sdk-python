"""Async HITL with a REQUIRE_APPROVAL exactly as Core sends it.

Core's evaluate response carries no ``approval_id`` and no workflow/run/activity
ids; the approval poll is keyed by those ids. Drives a REAL
``create_agent(middleware=[mw])`` graph through the shipped ``CoreAdapter`` and
``ApprovalPoller``; only the transport is faked. Approved → the tool runs once,
and the poll names the tool call's ids. Rejected or expired → it never runs.
"""

from __future__ import annotations

import json

import httpx
import pytest
from openbox_core.client import EvaluationClient
from openbox_core.errors import ApprovalExpiredError, ApprovalRejectedError

from openbox_langchain.middleware import (
    OpenBoxLangChainMiddleware,
    OpenBoxLangChainMiddlewareOptions,
)

pytest.importorskip("langchain.agents", reason="middleware e2e needs the [agent] extra")

from tests.test_refusals_and_outages import API_KEY, API_URL, TOOL, _run

CORE_REQUIRE_APPROVAL = {
    "governance_event_id": "8d2c7a0e-0000-4000-8000-000000000001",
    "verdict": "require_approval",
    "action": "require_approval",
    "risk_score": 0.5,
    "fallback_used": False,
    "reason": "needs a human",
}


class ApprovalCore:
    """REQUIRE_APPROVAL on the governed tool's start; ``decision`` on each poll."""

    def __init__(self, decision):
        self.decision = decision
        self.tool_start: dict | None = None
        self.polls: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if request.url.path.endswith("/governance/approval"):
            self.polls.append(body)
            return httpx.Response(200, json=self.decision)
        if body.get("event_type") == "ActivityStarted" and body.get("activity_type") == TOOL:
            self.tool_start = body
            return httpx.Response(200, json=CORE_REQUIRE_APPROVAL)
        return httpx.Response(200, json={"verdict": "allow"})


def _middleware(core: ApprovalCore) -> OpenBoxLangChainMiddleware:
    mw = OpenBoxLangChainMiddleware(
        OpenBoxLangChainMiddlewareOptions(
            api_url=API_URL,
            api_key=API_KEY,
            approval_poll_interval_seconds=0.01,
        )
    )
    t = httpx.MockTransport(core)
    client = EvaluationClient(API_URL, API_KEY, transport=t, async_transport=t)
    mw._runtime.gate._client = client
    mw._runtime.adapter._poller._client = client  # the shipped poller, faked transport
    return mw


async def _ainvoke(decision):
    core = ApprovalCore(decision)
    mw = _middleware(core)
    try:
        agent, calls = _run(mw)
        error = None
        try:
            await agent.ainvoke({"messages": [{"role": "user", "content": "hello"}]})
        except Exception as exc:  # asserted by the caller
            error = exc
        return core, calls["n"], error
    finally:
        mw.close()


async def test_approved_tool_runs_exactly_once():
    core, runs, error = await _ainvoke({"action": "allow"})
    assert error is None
    assert runs == 1
    assert len(core.polls) == 1
    start, poll = core.tool_start, core.polls[0]
    assert start is not None
    assert (poll["workflow_id"], poll["run_id"], poll["activity_id"]) == (
        start["workflow_id"], start["run_id"], start["activity_id"],
    )


async def test_rejected_tool_never_runs():
    core, runs, error = await _ainvoke({"action": "block", "reason": "human said no"})
    assert isinstance(error, ApprovalRejectedError)
    assert "human said no" in str(error)
    assert runs == 0
    assert len(core.polls) == 1


async def test_expired_tool_never_runs():
    _, runs, error = await _ainvoke({"expired": True, "reason": "window closed"})
    assert isinstance(error, ApprovalExpiredError)
    assert runs == 0


class ApproveEverythingCore:
    """REQUIRE_APPROVAL on every ActivityStarted (pre-screen, LLM, tool)."""

    def __init__(self):
        self.started: list[tuple[str, str, str]] = []
        self.polls: list[tuple[str, str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        ids = (body.get("workflow_id"), body.get("run_id"), body.get("activity_id"))
        if request.url.path.endswith("/governance/approval"):
            self.polls.append(ids)
            return httpx.Response(200, json={"action": "allow"})
        if body.get("event_type") == "ActivityStarted":
            self.started.append(ids)
            return httpx.Response(200, json=CORE_REQUIRE_APPROVAL)
        return httpx.Response(200, json={"verdict": "allow"})


async def test_every_async_approval_polls_its_own_event_ids():
    """Pre-screen, model-call and tool approvals each poll with the ids of the
    event Core evaluated — never empty ids."""
    core = ApproveEverythingCore()
    mw = _middleware(core)  # type: ignore[arg-type]
    try:
        agent, calls = _run(mw)
        await agent.ainvoke({"messages": [{"role": "user", "content": "hello"}]})
    finally:
        mw.close()
    assert calls["n"] == 1
    assert core.polls, "no approval was polled"
    activity_ids = {a for _, _, a in core.polls}
    assert any(a.endswith("-pre") for a in activity_ids)  # the pre-screen
    assert set(core.polls) <= set(core.started)
    assert all(all(part for part in ids) for ids in core.polls)
