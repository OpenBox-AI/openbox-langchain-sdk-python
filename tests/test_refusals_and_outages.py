"""Core refusals always block; outages retry, then follow on_api_error loudly.

Drives a REAL ``create_agent(middleware=[mw])`` graph. Only the transport is
faked: the middleware's gate talks to the base SDK's ``EvaluationClient``
through an ``httpx.MockTransport``, so refusal classification, outage retry
and fail-open logging all run as shipped (the base release carrying
openbox-sdk-python #25).

Refusal contract (core PR #258): HTTP 401/402/403, or any body with
``refusal: true``, blocks whatever ``on_api_error`` says and is never retried.
"""

from __future__ import annotations

import logging

import httpx
import openbox_core.client as core_client
import pytest
from openbox_core.client import EvaluationClient
from openbox_core.errors import GovernanceAPIError, GovernanceRefusedError

from openbox_langchain.middleware import (
    OpenBoxLangChainMiddleware,
    OpenBoxLangChainMiddlewareOptions,
)

pytest.importorskip("langchain.agents", reason="middleware e2e needs the [agent] extra")
from langchain.agents import create_agent

from tests.test_middleware_e2e import FakeToolCallingModel, _echo_tool

API_URL = "https://test.openbox.ai"
API_KEY = "obx_test_123"
FAIL_OPEN_LOG = (
    "OpenBox governance unavailable — action allowed without policy evaluation (fail_open)"
)
TOOL = "echo_tool"

QUOTA_BODY = {
    "code": 402,
    "message": (
        "evaluation limit reached (1000/1000 this month). Visit Billing to activate your plan."
    ),
    "refusal": True,
    "refusal_reason": "EVALUATION_CAP_REACHED",
    "error": "quota_exceeded",
    "current": 1000,
    "limit": 1000,
    "upgrade_url": "https://platform.openbox.ai/billing",
}

REFUSALS = [
    pytest.param(402, QUOTA_BODY, "EVALUATION_CAP_REACHED", id="402-quota"),
    pytest.param(
        401,
        {"code": 401, "message": "invalid token or agent identity", "refusal": True,
         "refusal_reason": "AUTH_REJECTED"},
        "AUTH_REJECTED",
        id="401-auth-rejected",
    ),
    pytest.param(403, None, None, id="403-no-body"),
    pytest.param(
        503,
        {"code": 503, "message": "licence", "refusal": True, "refusal_reason": "LICENSE_INVALID"},
        "LICENSE_INVALID",
        id="503-refusal-flag-wins",
    ),
]


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch):
    monkeypatch.setattr(core_client, "_RETRY_BACKOFF_SECONDS", 0.0)


class FakeCore:
    """Answers the governed tool's ToolStarted with ``outcome``; ALLOWs the rest."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.tool_started_calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content or b"{}")
        is_tool_start = (
            body.get("event_type") == "ActivityStarted" and body.get("activity_type") == TOOL
        )
        if not is_tool_start:
            return httpx.Response(200, json={"verdict": "allow"})
        self.tool_started_calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        status, payload = self.outcome
        return httpx.Response(status) if payload is None else httpx.Response(status, json=payload)


def _middleware(
    core: FakeCore, on_api_error: str = "fail_open", timeout: float = 30.0
) -> OpenBoxLangChainMiddleware:
    mw = OpenBoxLangChainMiddleware(
        OpenBoxLangChainMiddlewareOptions(
            api_url=API_URL, api_key=API_KEY, on_api_error=on_api_error
        )
    )
    transport = httpx.MockTransport(core)
    mw._runtime.gate._client = EvaluationClient(
        API_URL, API_KEY, on_api_error=on_api_error, timeout_seconds=timeout,
        transport=transport, async_transport=transport,
    )
    return mw


class FakeClock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _run(mw: OpenBoxLangChainMiddleware):
    tool = _echo_tool()
    agent = create_agent(model=FakeToolCallingModel(), tools=[tool], middleware=[mw])
    return agent, tool.__dict__["_calls"]


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
@pytest.mark.parametrize(("status", "body", "refusal_reason"), REFUSALS)
def test_sync_refusal_blocks_and_tool_runs_zero_times(status, body, refusal_reason, on_api_error):
    core = FakeCore((status, body))
    mw = _middleware(core, on_api_error)
    try:
        agent, calls = _run(mw)
        with pytest.raises(GovernanceRefusedError) as exc_info:
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert calls["n"] == 0
        assert core.tool_started_calls == 1  # never retried
        assert exc_info.value.status_code == status
        assert exc_info.value.refusal_reason == refusal_reason
    finally:
        mw.close()


@pytest.mark.parametrize(("status", "body", "refusal_reason"), REFUSALS)
async def test_async_refusal_blocks_and_tool_runs_zero_times(status, body, refusal_reason):
    core = FakeCore((status, body))
    mw = _middleware(core)
    try:
        agent, calls = _run(mw)
        with pytest.raises(GovernanceRefusedError):
            await agent.ainvoke({"messages": [{"role": "user", "content": "hello"}]})
        assert calls["n"] == 0
        assert core.tool_started_calls == 1
    finally:
        mw.close()


def test_refusal_message_carries_core_message_and_upgrade_url():
    mw = _middleware(FakeCore((402, QUOTA_BODY)))
    try:
        agent, _ = _run(mw)
        with pytest.raises(GovernanceRefusedError) as exc_info:
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert "evaluation limit reached (1000/1000 this month)" in str(exc_info.value)
        assert exc_info.value.upgrade_url == "https://platform.openbox.ai/billing"
    finally:
        mw.close()


def test_timeout_retried_then_fail_open_runs_tool_and_logs_error(caplog):
    core = FakeCore(httpx.ReadTimeout("core is slow"))
    mw = _middleware(core)
    try:
        agent, calls = _run(mw)
        with caplog.at_level(logging.ERROR, logger="openbox_core.client"):
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert core.tool_started_calls == core_client._EVALUATE_MAX_ATTEMPTS  # retried
        assert calls["n"] == 1  # fail_open: allowed …
        assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)  # … loudly
    finally:
        mw.close()


def test_slow_but_healthy_core_answers_on_the_first_attempt(monkeypatch):
    """The first attempt gets the whole governance timeout: Core answering in
    25 s of 30 s is neither cut short nor retried, and its verdict holds."""
    clock = FakeClock()
    monkeypatch.setattr(core_client, "time", clock)
    seen = []

    class SlowCore(FakeCore):
        def __call__(self, request):
            seen.append(request.extensions["timeout"]["read"])
            clock.now += 25.0
            return super().__call__(request)

    core = SlowCore((200, {"verdict": "allow"}))
    mw = _middleware(core, timeout=30.0)
    try:
        agent, calls = _run(mw)
        agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert core.tool_started_calls == 1
        assert calls["n"] == 1
        assert seen and all(t == 30.0 for t in seen)  # every event: full timeout
    finally:
        mw.close()


def test_slow_timeout_is_not_retried_and_fails_open_loudly(monkeypatch, caplog):
    """A timeout that used the whole budget adds no retry latency."""
    clock = FakeClock()
    monkeypatch.setattr(core_client, "time", clock)

    class HungCore(FakeCore):
        def __call__(self, request):
            response = super().__call__(request)
            if self.tool_started_calls and response.status_code == 202:
                clock.now += request.extensions["timeout"]["read"]  # used it all
                raise httpx.ReadTimeout("core hung")
            return response

    core = HungCore((202, None))  # the governed start hangs; all else ALLOWs
    mw = _middleware(core)
    try:
        agent, calls = _run(mw)
        with caplog.at_level(logging.ERROR, logger="openbox_core.client"):
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert core.tool_started_calls == 1  # not retried
        assert calls["n"] == 1  # fail_open
        assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)
    finally:
        mw.close()


def test_timeout_retried_then_fail_closed_blocks_the_tool():
    core = FakeCore(httpx.ReadTimeout("core is slow"))
    mw = _middleware(core, "fail_closed")
    try:
        agent, calls = _run(mw)
        with pytest.raises(GovernanceAPIError):
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert core.tool_started_calls == core_client._EVALUATE_MAX_ATTEMPTS
        assert calls["n"] == 0
    finally:
        mw.close()


async def test_503_retried_then_fail_open(caplog):
    core = FakeCore((503, {"code": 503, "message": "upstream down"}))
    mw = _middleware(core)
    try:
        agent, calls = _run(mw)
        with caplog.at_level(logging.ERROR, logger="openbox_core.client"):
            await agent.ainvoke({"messages": [{"role": "user", "content": "hello"}]})
        assert core.tool_started_calls == core_client._EVALUATE_MAX_ATTEMPTS
        assert calls["n"] == 1
        assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)
    finally:
        mw.close()


@pytest.mark.parametrize("status", [400, 404, 409, 413, 422])
def test_other_4xx_not_retried_and_fail_open_logged(status, caplog):
    core = FakeCore((status, {"code": status, "message": "invalid event_type"}))
    mw = _middleware(core)
    try:
        agent, calls = _run(mw)
        with caplog.at_level(logging.ERROR, logger="openbox_core.client"):
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert core.tool_started_calls == 1
        assert calls["n"] == 1
        assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)
    finally:
        mw.close()


def test_block_verdict_unchanged():
    core = FakeCore((200, {"verdict": "block", "reason": "policy says no"}))
    mw = _middleware(core)
    try:
        agent, calls = _run(mw)
        with pytest.raises(Exception, match="policy says no") as exc_info:
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert not isinstance(exc_info.value, GovernanceRefusedError)
        assert calls["n"] == 0
        assert core.tool_started_calls == 1
    finally:
        mw.close()


def test_allow_verdict_unchanged(caplog):
    core = FakeCore((200, {"verdict": "allow"}))
    mw = _middleware(core)
    try:
        agent, calls = _run(mw)
        with caplog.at_level(logging.ERROR):
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert calls["n"] == 1
        assert core.tool_started_calls == 1
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    finally:
        mw.close()


@pytest.mark.parametrize("status", [401, 403])
def test_auth_refusal_is_still_the_base_auth_error(status):
    """A 401/403 refusal is also the base's OpenBoxAuthError, the class
    openbox-sdk-python 1.4.0 raised, so callers catching it still see it."""
    from openbox_core.errors import OpenBoxAuthError

    core = FakeCore((status, {"code": status, "message": "no", "refusal": True}))
    mw = _middleware(core)
    try:
        agent, calls = _run(mw)
        with pytest.raises(OpenBoxAuthError) as exc_info:
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert isinstance(exc_info.value, GovernanceRefusedError)
        assert calls["n"] == 0
    finally:
        mw.close()


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
@pytest.mark.parametrize("body", [{}, {"verdict": "deny"}, {"verdict": None}])
def test_malformed_200_blocks_and_tool_runs_zero_times(body, on_api_error):
    """A 200 with no valid verdict is a contract violation: BLOCK in every
    mode, never a fail-open ALLOW."""
    core = FakeCore((200, body))
    mw = _middleware(core, on_api_error)
    try:
        agent, calls = _run(mw)
        with pytest.raises(Exception, match="malformed response"):
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
        assert calls["n"] == 0
        assert core.tool_started_calls == 1
    finally:
        mw.close()
