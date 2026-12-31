"""Offline unit and HTTP integration tests for the Phase 2 SHAR dashboard backend."""

from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request

import pytest

import shar
from dashboard.backend.scenarios import (
    UnknownScenarioError,
    list_scenarios,
    run_scenario,
)
from dashboard.backend.serializer import serialize_scenario_run
from dashboard.backend.server import create_server


@pytest.fixture
def api_server():
    """Starts an ephemeral ThreadingHTTPServer bound to 127.0.0.1 on an OS-assigned port."""
    server = create_server(host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    try:
        yield server, base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _request_json(
    url: str,
    method: str = "GET",
    payload: object = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, object]]:
    data: bytes | None = raw_body
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Direct Runtime Scenario Execution Tests
# ---------------------------------------------------------------------------


def test_retry_scenario_executes_twice_through_real_shar_runtime():
    """Attempt 1 fails with ConnectionError; permitted retry succeeds and verifies."""
    run_output = run_scenario("transient_retry_success")
    res = run_output.recovery_result

    assert res.task_name == "sync_inventory_records"
    assert res.status.value == "recovered_via_retry"
    assert res.is_success is True
    assert res.is_verified is True
    assert res.total_attempts == 2
    assert len(res.attempts) == 2

    # Attempt 1: failed transiently, classified, diagnosed, and authorized RETRY
    attempt_1 = res.attempts[0]
    assert attempt_1.attempt_number == 1
    assert attempt_1.task_result.is_success is False
    assert attempt_1.task_result.exception_type == "ConnectionError"
    assert attempt_1.classification is not None
    assert attempt_1.classification.category.value == "transient"
    assert attempt_1.classification.is_retryable is True
    assert attempt_1.diagnosis is not None
    assert attempt_1.diagnosis.root_cause == "network_connectivity"
    assert attempt_1.decision is not None
    assert attempt_1.decision.action.value == "retry"
    assert attempt_1.decision.is_safe_to_retry is True
    assert attempt_1.decision.delay_seconds == pytest.approx(0.02)

    # Attempt 2: succeeded and passed semantic OutputVerifier
    attempt_2 = res.attempts[1]
    assert attempt_2.attempt_number == 2
    assert attempt_2.task_result.is_success is True
    assert attempt_2.task_result.output["attempt"] == 2
    assert attempt_2.task_result.output["records_synced"] == 24

    assert res.verification is not None
    assert res.verification.status.value == "verified"
    assert res.verification.verifier_name == "verify_sync_output"
    assert res.correlation_id.startswith("dash-")


def test_scenario_logs_are_real_jsonformatter_events_without_handler_leaks():
    """Repeated runs capture clean JSON logs and never leak loggers or duplicate handlers."""
    before_manager_keys = set(logging.Logger.manager.loggerDict.keys())

    first = serialize_scenario_run(run_scenario("transient_retry_success"))
    second = serialize_scenario_run(run_scenario("transient_retry_success"))

    after_manager_keys = set(logging.Logger.manager.loggerDict.keys())
    assert after_manager_keys == before_manager_keys

    logs_1 = first["logs"]
    logs_2 = second["logs"]
    assert len(logs_1) > 0
    assert len(logs_1) == len(logs_2)

    cid_1 = first["recovery_result"]["correlation_id"]
    cid_2 = second["recovery_result"]["correlation_id"]
    assert cid_1 != cid_2

    # All emitted logs carry the exact run correlation_id and expected real SHAR phases
    assert all(entry["correlation_id"] == cid_1 for entry in logs_1)
    assert all(entry["correlation_id"] == cid_2 for entry in logs_2)

    messages_1 = [entry["message"] for entry in logs_1]
    assert any("Starting orchestration for task" in m for m in messages_1)
    assert any("Classified failure" in m for m in messages_1)
    assert any("Diagnosed task" in m for m in messages_1)
    assert any("Retry 1/2 authorized" in m for m in messages_1)
    assert any("completed successfully" in m for m in messages_1)
    assert any("output verified successfully" in m for m in messages_1)

    # Extra fields preserved cleanly by JsonFormatter
    retry_log = next(e for e in logs_1 if "Retry 1/2 authorized" in e["message"])
    assert retry_log["delay_seconds"] == pytest.approx(0.02)
    assert retry_log["attempt_number"] == 1


def test_unknown_scenario_raises_error():
    with pytest.raises(UnknownScenarioError, match="Unknown scenario"):
        run_scenario("non_existent_scenario")


# ---------------------------------------------------------------------------
# 2. Local HTTP API Integration Tests
# ---------------------------------------------------------------------------


def test_server_binds_only_to_loopback():
    with pytest.raises(ValueError, match="127.0.0.1"):
        create_server(host="0.0.0.0", port=0)

    server = create_server(host="127.0.0.1", port=0)
    try:
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()


def test_api_health_and_scenarios_endpoints(api_server):
    _, base_url = api_server

    status, health = _request_json(f"{base_url}/api/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["runtime"] == "shar"
    assert health["version"] == shar.__version__
    assert health["mode"] == "offline_deterministic"

    status, scenarios_resp = _request_json(f"{base_url}/api/scenarios")
    assert status == 200
    scenarios = scenarios_resp["scenarios"]
    assert len(scenarios) == 17
    assert scenarios[0]["scenario_id"] == "transient_retry_success"
    assert scenarios[0]["is_demonstration"] is True
    assert scenarios == list_scenarios()


def test_api_run_executes_retry_scenario_over_http(api_server):
    _, base_url = api_server

    status, payload = _request_json(
        f"{base_url}/api/run",
        method="POST",
        payload={"scenario_id": "transient_retry_success"},
    )
    assert status == 200
    assert payload["source"] == "real_shar_runtime"
    assert payload["scenario"]["scenario_id"] == "transient_retry_success"
    assert payload["task_config"]["is_idempotent"] is True

    rr = payload["recovery_result"]
    assert rr["status"] == "recovered_via_retry"
    assert rr["is_success"] is True
    assert rr["is_verified"] is True
    assert rr["total_attempts"] == 2
    assert len(rr["attempts"]) == 2
    assert rr["attempts"][0]["decision"]["action"] == "retry"
    assert rr["attempts"][1]["task_result"]["output"]["attempt"] == 2
    assert rr["verification"]["status"] == "verified"
    assert len(payload["logs"]) >= 7


def test_api_run_rejects_invalid_requests(api_server):
    _, base_url = api_server

    # 1. Unknown scenario_id -> 404
    status, body = _request_json(
        f"{base_url}/api/run",
        method="POST",
        payload={"scenario_id": "missing_scenario"},
    )
    assert status == 404
    assert body["error"] == "unknown_scenario"

    # 2. Missing scenario_id -> 400
    status, body = _request_json(
        f"{base_url}/api/run",
        method="POST",
        payload={},
    )
    assert status == 400
    assert body["error"] == "invalid_request"

    # 3. Unknown payload field -> 400
    status, body = _request_json(
        f"{base_url}/api/run",
        method="POST",
        payload={"scenario_id": "transient_retry_success", "extra": "bad"},
    )
    assert status == 400
    assert body["error"] == "invalid_request"

    # 4. Malformed JSON -> 400
    status, body = _request_json(
        f"{base_url}/api/run",
        method="POST",
        raw_body=b"{not-valid-json",
    )
    assert status == 400
    assert body["error"] == "invalid_json"

    # 5. Wrong method -> 405
    status, body = _request_json(f"{base_url}/api/run", method="GET")
    assert status == 405
    assert body["error"] == "method_not_allowed"

    # 6. Unknown endpoint -> 404
    status, body = _request_json(f"{base_url}/api/unknown", method="GET")
    assert status == 404
    assert body["error"] == "not_found"


@pytest.mark.parametrize(
    "scenario,status,attempts,verified",
    [
        ("non_idempotent_failure", "failed_non_idempotent", 1, False),
        ("fallback_recovery", "recovered_via_fallback", 2, True),
        ("verification_failed", "succeeded_first_attempt", 1, False),
        ("permanent_failure", "failed_permanent", 1, False),
        ("budget_exhaustion", "failed_budget_exceeded", 1, False),
        ("late_recovery", "recovered_via_retry", 3, True),
        ("retry_exhaustion", "failed_retries_exhausted", 4, False),
    ],
)
def test_scenario_outcomes(scenario, status, attempts, verified):
    payload = serialize_scenario_run(run_scenario(scenario))
    r = payload["recovery_result"]
    assert payload["scenario"]["is_demonstration"]
    assert (r["status"], r["total_attempts"], r["is_verified"]) == (
        status,
        attempts,
        verified,
    )
    assert all(row["correlation_id"] == r["correlation_id"] for row in payload["logs"])


def test_adaptive_only_vetoes_matching_retries(api_server):
    _, base = api_server
    for spec in list_scenarios():
        scenario = spec["scenario_id"]
        code, payload = _request_json(
            base + "/api/run", "POST", {"scenario_id": scenario, "adaptive": True}
        )
        assert code == 200 and payload["adaptive"] is True
        r = payload["recovery_result"]
        default = run_scenario(scenario).recovery_result
        if scenario in {"late_recovery", "retry_exhaustion", "invalid_output"}:
            assert r["total_attempts"] == 2
            assert r["status"] == "escalated"
            assert r["attempts"][-1]["decision"]["action"] == "escalate"
        else:
            assert r["status"] == default.status.value
            assert r["total_attempts"] == default.total_attempts
    assert (
        _request_json(
            base + "/api/run", "POST", {"scenario_id": scenario, "adaptive": "false"}
        )[0]
        == 400
    )


def test_offline_agent_endpoint_and_request_boundaries(api_server):
    _, base = api_server
    url = base + "/api/agent"
    code, agent = _request_json(url, "POST", {"planner": "scripted"})
    assert code == 200 and agent["verified"] and agent["output"] == "24"
    assert agent["tool_calls"] == 1
    assert agent["steps"][0]["recovery"]["status"] == "recovered_via_retry"
    assert _request_json(url, "POST", {"planner": "gemini"})[0] == 403
    assert (
        _request_json(url, "POST", {"planner": "scripted", "prompt": "custom"})[0]
        == 400
    )
    req = urllib.request.Request(
        url,
        data=b'{"planner":"scripted"}',
        headers={"Content-Type": "application/json", "Origin": "https://example.org"},
    )
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=3)
    assert err.value.code == 403


def test_live_config_required(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_server(port=0, enable_gemini=True)


def test_benchmark_dashboard_endpoint(api_server):
    _, base = api_server
    code, report = _request_json(base + "/api/benchmark", "POST", {})
    assert code == 200
    assert report["benchmark_metadata"]["scenario_count"] == 16
    a, b, c, d = report["baselines"].values()
    assert b["workflow_details"] == c["workflow_details"]
    assert (
        a["metrics"]["verified_success_count"] < b["metrics"]["verified_success_count"]
    )
    assert (
        d["metrics"]["total_execution_attempts"]
        < b["metrics"]["total_execution_attempts"]
    )
    assert (
        d["metrics"]["verified_success_count"] < b["metrics"]["verified_success_count"]
    )


@pytest.mark.parametrize(
    "use_tool,answer,verified",
    [
        (True, "24", True),
        (True, "124", False),
        (False, "24", False),
    ],
)
def test_agent_gemini_transport_is_offline_and_requires_evidence(
    use_tool, answer, verified
):
    from dashboard.backend.agent_demo import run_agent
    from shar.llm.gemini import GeminiProvider

    requests = []

    def transport(request, timeout):
        requests.append(json.loads(request.data))
        assert timeout == 20
        part = {"text": answer}
        if use_tool and len(requests) == 1:
            part = {
                "functionCall": {"name": "read_inventory", "args": {"batch_id": 7}},
                "thoughtSignature": "private-signature",
            }
        body = {
            "candidates": [
                {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}
            ]
        }
        return 200, {}, json.dumps(body).encode()

    agent = run_agent(
        GeminiProvider(
            api_key="offline-test-key", model="test-model", transport=transport
        )
    )
    assert agent["verified"] is verified
    assert agent["tool_calls"] == int(use_tool)
    assert len(requests) == 1 + int(use_tool)
    assert "private-signature" not in json.dumps(agent)
    assert "offline-test-key" not in json.dumps(agent)
    if use_tool:
        assert "private-signature" in json.dumps(requests[-1])
        assert agent["steps"][0]["recovery"]["is_verified"]


def test_live_endpoint_needs_confirmation_and_uses_server_model(
    api_server, monkeypatch
):
    server, base = api_server
    server.live_enabled = True
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    marker = object()
    from dashboard.backend import server as module

    def provider(*, model):
        assert model == "test-model"
        return marker

    def run(active):
        assert active is marker
        return {"status": "test-only"}

    monkeypatch.setattr(module, "GeminiProvider", provider)
    monkeypatch.setattr(module, "run_agent", run)
    url = base + "/api/agent"
    assert _request_json(url, "POST", {"planner": "gemini"})[0] == 403
    req = urllib.request.Request(
        url,
        data=b'{"planner":"gemini"}',
        headers={
            "Content-Type": "application/json",
            "X-SHAR-Live": "confirm",
            "Origin": base,
        },
    )
    with urllib.request.urlopen(req, timeout=3) as response:
        assert json.load(response) == {"status": "test-only"}


def test_adaptive_guard_does_not_stop_different_errors_or_leak_state():
    from shar import RecoveryOrchestrator, Task

    def changing_failures():
        item = next(outcomes)
        if isinstance(item, Exception):
            raise item
        return item

    task = Task(
        name="read",
        callable=changing_failures,
        max_retries=2,
        is_idempotent=True,
        verifier=lambda out: out == 24,
    )
    with RecoveryOrchestrator(adaptive=True, sleep_fn=lambda _: None) as runner:
        outcomes = iter([ConnectionError(), ConnectionError()])
        assert runner.execute(task).status.value == "escalated"
        outcomes = iter([ConnectionError(), BrokenPipeError(), 24])
        result = runner.execute(task)
        assert result.total_attempts == 3 and result.is_verified


@pytest.mark.parametrize(
    "name,expected,attempts,verdict",
    [
        ("ordinary_success", "succeeded_first_attempt", 1, "verified"),
        ("verified_success", "succeeded_first_attempt", 1, "verified"),
        ("unverified_success", "succeeded_first_attempt", 1, "unverified"),
        ("verification_inconclusive", "succeeded_first_attempt", 1, "inconclusive"),
        ("backup_failure", "escalated", 2, "failed"),
        ("bad_backup", "recovered_via_fallback", 2, "failed"),
        ("unknown_error", "failed_unknown", 1, "failed"),
        ("invalid_output", "failed_retries_exhausted", 4, "failed"),
        ("unsafe_timeout", "failed_timeout_unsafe", 1, "failed"),
    ],
)
def test_additional_lab_cases(name, expected, attempts, verdict):
    out = run_scenario(name)
    r = out.recovery_result
    assert out.scenario.is_demonstration
    assert (r.status.value, r.total_attempts, r.verification.status.value) == (
        expected,
        attempts,
        verdict,
    )


def test_compare_runs_have_independent_tasks_and_logs(api_server):
    _, base = api_server
    url = base + "/api/compare"
    for name, attempts in [
        ("late_recovery", [1, 3, 2]),
        ("fallback_recovery", [1, 2, 2]),
        ("non_idempotent_failure", [1, 1, 1]),
        ("unsafe_timeout", [1, 1, 1]),
    ]:
        code, data = _request_json(url, "POST", {"scenario_id": name})
        assert code == 200
        runs = data["runs"]
        assert [r["policy"] for r in runs] == ["Single attempt", "Standard", "Adaptive"]
        assert [r["recovery_result"]["total_attempts"] for r in runs] == attempts
        ids = set()
        for r in runs:
            cid = r["recovery_result"]["correlation_id"]
            assert all(log["correlation_id"] == cid for log in r["logs"])
            ids.add(cid)
        assert len(ids) == 3
    for payload, code in [
        ({}, 400),
        ({"scenario_id": "missing"}, 404),
        ({"scenario_id": "late_recovery", "adaptive": True}, 400),
    ]:
        assert _request_json(url, "POST", payload)[0] == code
