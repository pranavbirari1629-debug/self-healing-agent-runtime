"""Deterministic demonstration scenarios executed through the real SHAR runtime."""

from __future__ import annotations

from dataclasses import dataclass
import io
import logging
from typing import Any, Callable
import uuid

from shar.detector import FailureDetector
from shar.diagnosis import DiagnosisEngine
from shar.logger import JsonFormatter
from shar.models import RecoveryResult, Task
from shar.orchestrator import RecoveryOrchestrator
from shar.policy import RecoveryPolicy
from shar.runner import TaskRunner
from shar.verifier import OutputVerifier


class UnknownScenarioError(ValueError):
    """Raised when a caller requests a scenario ID that does not exist."""


@dataclass(frozen=True)
class ScenarioDefinition:
    """Metadata describing a deterministic demonstration scenario."""

    scenario_id: str
    title: str
    description: str
    expected_flow: str
    is_demonstration: bool
    task_factory: Callable[[], Task]

    def to_metadata(self) -> dict[str, Any]:
        """Returns JSON-safe scenario metadata clearly marked as a demonstration input."""
        return {
            "scenario_id": self.scenario_id,
            "title": self.title,
            "description": self.description,
            "expected_flow": self.expected_flow,
            "is_demonstration": self.is_demonstration,
        }


@dataclass(frozen=True)
class ScenarioRunOutput:
    """Bundle of real runtime artifacts produced by executing a scenario."""

    scenario: ScenarioDefinition
    task: Task
    recovery_result: RecoveryResult
    raw_json_logs: str


def _build_transient_retry_success_task() -> Task:
    """Builds a stateful Task whose first attempt fails transiently and second attempt succeeds."""
    attempt_counter = 0

    def sync_inventory_records(batch_id: str) -> dict[str, Any]:
        nonlocal attempt_counter
        attempt_counter += 1
        if attempt_counter == 1:
            raise ConnectionError(
                f"Simulated transient socket reset while syncing batch '{batch_id}'"
            )
        return {
            "status": "ok",
            "batch_id": batch_id,
            "records_synced": 24,
            "attempt": attempt_counter,
        }

    def verify_sync_output(output: Any) -> bool:
        return (
            isinstance(output, dict)
            and output.get("status") == "ok"
            and isinstance(output.get("records_synced"), int)
            and output["records_synced"] > 0
        )

    return Task(
        name="sync_inventory_records",
        callable=sync_inventory_records,
        kwargs={"batch_id": "batch-demo-01"},
        is_idempotent=True,
        max_retries=2,
        backoff_base_delay=0.02,
        backoff_factor=2.0,
        backoff_max_delay=0.2,
        jitter=False,
        verifier=verify_sync_output,
        metadata={"scenario": "transient_retry_success", "is_demonstration": True},
    )


_SCENARIOS: dict[str, ScenarioDefinition] = {
    "transient_retry_success": ScenarioDefinition(
        scenario_id="transient_retry_success",
        title="Transient Failure -> Permitted Retry -> Verified Recovery",
        description=(
            "Executes an idempotent task whose first attempt raises ConnectionError. "
            "FailureDetector classifies it as transient, DiagnosisEngine identifies "
            "network_connectivity, RecoveryPolicy authorizes retry with backoff, and "
            "OutputVerifier verifies the second attempt output."
        ),
        expected_flow="Attempt 1 (ConnectionError) -> Detect -> Diagnose -> Retry Policy -> Attempt 2 (Success) -> Verified",
        is_demonstration=True,
        task_factory=_build_transient_retry_success_task,
    ),
}


def list_scenarios() -> list[dict[str, Any]]:
    """Lists all registered deterministic demonstration scenarios."""
    return [defn.to_metadata() for defn in _SCENARIOS.values()]


def run_scenario(scenario_id: str) -> ScenarioRunOutput:
    """Executes the named scenario through real SHAR components and captures JSON logs."""
    if not isinstance(scenario_id, str) or scenario_id not in _SCENARIOS:
        raise UnknownScenarioError(
            f"Unknown scenario '{scenario_id}'. Available: {sorted(_SCENARIOS.keys())}"
        )

    definition = _SCENARIOS[scenario_id]
    task = definition.task_factory()
    correlation_id = f"dash-{uuid.uuid4().hex[:12]}"

    log_buffer = io.StringIO()
    run_logger = logging.Logger(f"shar.dashboard.{correlation_id}", level=logging.DEBUG)
    run_logger.propagate = False
    handler = logging.StreamHandler(log_buffer)
    handler.setFormatter(JsonFormatter())
    run_logger.addHandler(handler)

    runner = TaskRunner(logger=run_logger)
    detector = FailureDetector(logger=run_logger)
    diagnosis_engine = DiagnosisEngine(logger=run_logger)
    policy = RecoveryPolicy(logger=run_logger)
    verifier = OutputVerifier(logger=run_logger)
    orchestrator = RecoveryOrchestrator(
        runner=runner,
        detector=detector,
        diagnosis_engine=diagnosis_engine,
        policy=policy,
        verifier=verifier,
        logger=run_logger,
    )

    try:
        recovery_result = orchestrator.execute(task, correlation_id=correlation_id)
    finally:
        orchestrator.close()
        runner.close()
        handler.flush()
        run_logger.removeHandler(handler)
        handler.close()

    return ScenarioRunOutput(
        scenario=definition,
        task=task,
        recovery_result=recovery_result,
        raw_json_logs=log_buffer.getvalue(),
    )
