"""Deterministic demonstration scenarios executed through the real SHAR runtime."""

from __future__ import annotations

import io
import logging
import uuid
from dataclasses import dataclass, replace
from threading import Event
from typing import Any, Callable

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
            and output["records_synced"] == 24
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


def _offline_read():
    raise ConnectionError("Inventory service unavailable")


def _invalid_batch():
    raise ValueError("Missing required batch identifier")


def _lost_receipt():
    raise ConnectionError(
        "Dispatch receipt lost. The parcel may already be in transit."
    )


def _late_recovery():
    attempts = 0

    def read():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return _offline_read()
        return 24

    return Task(
        name="read_inventory",
        callable=read,
        is_idempotent=True,
        max_retries=3,
        backoff_base_delay=0.02,
        verifier=lambda count: count == 24,
    )


def _unexpected():
    class UnclassifiedFailure(Exception):
        pass

    raise UnclassifiedFailure("No rule matches this failure.")


def _verifier_offline(_):
    raise ConnectionError("Verification service is unavailable.")


def _fallback(*, count=24, offline=False):
    cache = Task(
        name="read_snapshot",
        callable=_offline_read if offline else lambda: {"count": count, "version": 7},
        is_idempotent=True,
        verifier=lambda row: row == {"count": 24, "version": 7},
    )
    return Task(
        name="read_primary",
        callable=_offline_read,
        is_idempotent=True,
        max_retries=0,
        fallback=cache,
    )


_SCENARIOS: dict[str, ScenarioDefinition] = {
    "transient_retry_success": ScenarioDefinition(
        scenario_id="transient_retry_success",
        title="Transient network failure",
        description="The inventory sync loses its connection once. A safe retry can complete the batch.",
        expected_flow="Connection error → Retry → Verified",
        is_demonstration=True,
        task_factory=_build_transient_retry_success_task,
    ),
    "non_idempotent_failure": ScenarioDefinition(
        "non_idempotent_failure",
        "Duplicate dispatch risk",
        "The receipt is missing. Repeating a dispatch could ship the same parcel twice.",
        "Lost receipt → Block retry",
        True,
        lambda: Task(
            name="dispatch_parcel",
            callable=_lost_receipt,
            max_retries=3,
            is_idempotent=False,
        ),
    ),
    "fallback_recovery": ScenarioDefinition(
        "fallback_recovery",
        "Backup inventory",
        "The primary store is offline. Check the count and version of a local snapshot.",
        "Primary unavailable → Fallback → Verified",
        True,
        _fallback,
    ),
    "verification_failed": ScenarioDefinition(
        "verification_failed",
        "Incomplete batch",
        "The import finishes with 23 records. The verifier expects exactly 24.",
        "Execution succeeds → Verification fails",
        True,
        lambda: Task(
            name="import_batch", callable=lambda: 23, verifier=lambda count: count == 24
        ),
    ),
    "permanent_failure": ScenarioDefinition(
        "permanent_failure",
        "Invalid batch data",
        "A missing batch ID requires a corrected request. Repeating the same input cannot fix it.",
        "Invalid input → Stop",
        True,
        lambda: Task(
            name="validate_batch",
            callable=_invalid_batch,
            max_retries=3,
            is_idempotent=True,
        ),
    ),
    "budget_exhaustion": ScenarioDefinition(
        "budget_exhaustion",
        "Recovery budget",
        "The next retry needs a 500 ms delay. Only 250 ms are available for recovery.",
        "Connection error → Budget exceeded",
        True,
        lambda: Task(
            name="fetch_manifest",
            callable=_offline_read,
            max_retries=2,
            is_idempotent=True,
            recovery_budget_seconds=0.25,
            backoff_base_delay=0.5,
            jitter=False,
        ),
    ),
    "late_recovery": ScenarioDefinition(
        "late_recovery",
        "Delayed recovery",
        "The service returns on attempt three. Compare standard retries with early escalation under the adaptive guard.",
        "Two matching failures → Third attempt or escalation",
        True,
        _late_recovery,
    ),
    "retry_exhaustion": ScenarioDefinition(
        "retry_exhaustion",
        "Persistent outage",
        "The service stays offline. The adaptive guard can avoid two unnecessary attempts.",
        "Repeated failures → Retry limit or escalation",
        True,
        lambda: Task(
            name="fetch_inventory",
            callable=_offline_read,
            max_retries=3,
            is_idempotent=True,
            backoff_base_delay=0.02,
        ),
    ),
    "ordinary_success": ScenarioDefinition(
        "ordinary_success",
        "Clean execution",
        "The first read returns the expected value.",
        "Read → Verified",
        True,
        lambda: Task(
            name="read_count",
            callable=lambda: 24,
            verifier=lambda n: n == 24,
            is_idempotent=True,
        ),
    ),
    "verified_success": ScenarioDefinition(
        "verified_success",
        "Verified read",
        "Check that every expected record arrived.",
        "Fetch → Check IDs → Verified",
        True,
        lambda: Task(
            name="read_ids",
            callable=lambda: list(range(24)),
            verifier=lambda ids: set(ids) == set(range(24)) and len(ids) == 24,
            is_idempotent=True,
        ),
    ),
    "unverified_success": ScenarioDefinition(
        "unverified_success",
        "Unchecked answer",
        "The read finishes without a verifier.",
        "Read → Unverified",
        True,
        lambda: Task(name="read_unchecked", callable=lambda: 24, is_idempotent=True),
    ),
    "verification_inconclusive": ScenarioDefinition(
        "verification_inconclusive",
        "Verifier outage",
        "The output check itself fails.",
        "Read → Inconclusive",
        True,
        lambda: Task(
            name="verify_count",
            callable=lambda: 24,
            verifier=_verifier_offline,
            is_idempotent=True,
        ),
    ),
    "backup_failure": ScenarioDefinition(
        "backup_failure",
        "Failed backup",
        "Both the primary and backup are offline.",
        "Read → Fallback → Escalate",
        True,
        lambda: _fallback(offline=True),
    ),
    "bad_backup": ScenarioDefinition(
        "bad_backup",
        "Stale backup",
        "The backup returns only 23 of 24 records.",
        "Read → Fallback → Verification fails",
        True,
        lambda: _fallback(count=23),
    ),
    "unknown_error": ScenarioDefinition(
        "unknown_error",
        "Unknown failure",
        "The failure has no classification rule.",
        "Read → Stop",
        True,
        lambda: Task(name="unknown_read", callable=_unexpected, is_idempotent=True),
    ),
    "invalid_output": ScenarioDefinition(
        "invalid_output",
        "Empty payload",
        "Each read returns an empty list. Validation requires at least one item.",
        "Read → Validate → Retry or escalate",
        True,
        lambda: Task(
            name="read_payload",
            callable=list,
            validator=bool,
            is_idempotent=True,
            backoff_base_delay=0.01,
        ),
    ),
    "unsafe_timeout": ScenarioDefinition(
        "unsafe_timeout",
        "Lost timeout response",
        "An unfinished request may still be running. No overlapping attempts are allowed.",
        "Deadline → Block retry",
        True,
        lambda: Task(
            name="delayed_receipt",
            callable=Event().wait,
            args=(0.1,),
            timeout_seconds=0.005,
            is_idempotent=True,
        ),
    ),
}


def list_scenarios() -> list[dict[str, Any]]:
    """Lists all registered deterministic demonstration scenarios."""
    return [defn.to_metadata() for defn in _SCENARIOS.values()]


def run_scenario(
    scenario_id: str, *, adaptive: bool = False, single: bool = False
) -> ScenarioRunOutput:
    """Executes the named scenario through real SHAR components and captures JSON logs."""
    if not isinstance(scenario_id, str) or scenario_id not in _SCENARIOS:
        raise UnknownScenarioError(
            f"Unknown scenario '{scenario_id}'. Available: {sorted(_SCENARIOS.keys())}"
        )

    definition = _SCENARIOS[scenario_id]
    task = definition.task_factory()
    if single:
        # Keep the same callable and verifier, with no path to another attempt.
        task = replace(task, max_retries=0, fallback=None)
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
        adaptive=adaptive,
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
