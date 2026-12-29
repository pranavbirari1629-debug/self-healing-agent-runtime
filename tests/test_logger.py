"""Unit and integration tests for structured JSON logging and hygiene across runtime layers."""

import io
import json
import logging
import sys

from shar.agent import Agent, AgentAction, AgentActionType, AgentStatus, ScriptedPlanner
from shar.logger import JsonFormatter, setup_logger
from shar.models import Task
from shar.orchestrator import RecoveryOrchestrator
from shar.runner import TaskRunner
from shar.tools import ToolExecutionStatus, ToolOrchestratorBridge, ToolRegistry, ToolSpec


def test_json_formatter_preserves_structured_extra_fields():
    stream = io.StringIO()
    logger = setup_logger("shar.test.logger.extras", level=logging.DEBUG, stream=stream)
    logger.handlers.clear()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)

    logger.info(
        "Recovery attempt evaluated",
        extra={
            "correlation_id": "cid-extra-1",
            "task_name": "sync_records",
            "status": "recovered_via_retry",
            "attempts": 2,
            "verification": "verified",
            "tool_name": "db_upsert",
            "delay": 0.25,
            "custom_tag": "canary",
        },
    )

    payload = json.loads(stream.getvalue().strip())
    assert payload["level"] == "INFO"
    assert payload["logger"] == "shar.test.logger.extras"
    assert payload["message"] == "Recovery attempt evaluated"
    assert payload["correlation_id"] == "cid-extra-1"
    assert payload["task_name"] == "sync_records"
    assert payload["status"] == "recovered_via_retry"
    assert payload["attempts"] == 2
    assert payload["verification"] == "verified"
    assert payload["tool_name"] == "db_upsert"
    assert payload["delay"] == 0.25
    assert payload["custom_tag"] == "canary"


def test_json_formatter_sanitizes_message_extras_and_exc_info():
    stream = io.StringIO()
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="shar.test.sanitize",
        level=logging.ERROR,
        pathname=__file__,
        lineno=42,
        msg='Failed with {"api_key": "short1"} and token sk-dummy-token-0001',
        args=(),
        exc_info=None,
    )
    record.correlation_id = "cid-sec-1"
    record.api_key = "pw12"
    record.tool_name = "tool_a"
    record.details = {"authorization": "Bearer tiny1", "note": "key=abcd"}

    try:
        raise RuntimeError("Upstream error using password=pw99 and sk-dummy-exc-9999")
    except RuntimeError:
        record.exc_info = sys.exc_info()

    rendered = formatter.format(record)
    payload = json.loads(rendered)

    assert "short1" not in rendered
    assert "sk-dummy-token-0001" not in rendered
    assert "pw12" not in rendered
    assert "tiny1" not in rendered
    assert "abcd" not in rendered
    assert "pw99" not in rendered
    assert "sk-dummy-exc-9999" not in rendered

    assert payload["correlation_id"] == "cid-sec-1"
    assert payload["tool_name"] == "tool_a"
    assert payload["api_key"] == "[REDACTED]"
    assert payload["details"]["authorization"] == "[REDACTED]"
    assert "[REDACTED]" in payload["message"]
    assert "[REDACTED]" in payload["exc_info"]


def test_setup_logger_prevents_duplicate_handlers_and_propagation():
    name = "shar.test.logger.singleton"
    logger = logging.getLogger(name)
    logger.handlers.clear()

    stream = io.StringIO()
    first = setup_logger(name, level=logging.INFO, stream=stream)
    second = setup_logger(name, level=logging.INFO, stream=stream)

    assert first is second
    assert len(first.handlers) == 1
    assert first.propagate is False

    first.info("Ping test", extra={"status": "ok"})
    line = stream.getvalue().strip()
    assert line.count("\n") == 0
    parsed = json.loads(line)
    assert parsed["message"] == "Ping test"
    assert parsed["status"] == "ok"


def test_runner_sanitizes_exception_and_validation_logs_and_results():
    stream = io.StringIO()
    logger = logging.getLogger("shar.test.runner.hygiene")
    logger.handlers.clear()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    runner = TaskRunner(logger=logger)
    try:
        # 1. Task raising exception containing secrets
        def boom():
            raise RuntimeError('Auth failed with {"token": "sk-dummy-boom-1234"} and password=pw1')

        res1 = runner.run(Task(name="boom_task", callable=boom))
        assert not res1.is_success
        assert "sk-dummy-boom-1234" not in (res1.exception_message or "")
        assert "pw1" not in (res1.exception_message or "")
        assert "sk-dummy-boom-1234" not in (res1.traceback_str or "")
        assert "[REDACTED]" in (res1.exception_message or "")

        # 2. Task returning sensitive payload that fails validation
        res2 = runner.run(
            Task(
                name="val_fail_task",
                callable=lambda: {"api_key": "short9", "status": "bad"},
                validator=lambda d: d.get("status") == "ok",
            )
        )
        assert not res2.is_success
        assert "short9" not in (res2.exception_message or "")
        assert "[REDACTED]" in (res2.exception_message or "")

        log_text = stream.getvalue()
        assert "sk-dummy-boom-1234" not in log_text
        assert "pw1" not in log_text
        assert "short9" not in log_text
    finally:
        runner.close()


def test_bridge_and_agent_sanitize_errors_and_logs():
    stream = io.StringIO()
    logger = logging.getLogger("shar.test.agent.hygiene")
    logger.handlers.clear()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="leaky_tool",
            description="Fails with a secret in error",
            callable=lambda: (_ for _ in ()).throw(
                RuntimeError("Client failed: api_key=tiny77 and sk-dummy-tool-4242")
            ),
            is_idempotent=False,
        )
    )
    orchestrator = RecoveryOrchestrator(sleep_fn=lambda _: None)
    bridge = ToolOrchestratorBridge(registry=registry, orchestrator=orchestrator, logger=logger)
    try:
        tool_res = bridge.execute_tool("leaky_tool", {})
        assert tool_res.status == ToolExecutionStatus.EXECUTION_FAILED
        assert "tiny77" not in (tool_res.error or "")
        assert "sk-dummy-tool-4242" not in (tool_res.error or "")
        assert "[REDACTED]" in (tool_res.error or "")

        class LeakyPlanner:
            def plan(self, goal, available_tools, history):
                raise RuntimeError('Planner error: {"api_key": "short_plan_secret"}')

        agent = Agent(bridge=bridge, planner=LeakyPlanner(), logger=logger)
        agent_res = agent.run("Test goal")
        assert agent_res.status == AgentStatus.PLANNING_ERROR
        assert "short_plan_secret" not in (agent_res.error or "")
        assert "[REDACTED]" in (agent_res.error or "")

        log_text = stream.getvalue()
        assert "short_plan_secret" not in log_text
        assert "tiny77" not in log_text
        assert "sk-dummy-tool-4242" not in log_text
    finally:
        orchestrator.close()
