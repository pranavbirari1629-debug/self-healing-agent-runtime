"""Serialization helpers converting real SHAR runtime outputs into JSON payloads."""

from __future__ import annotations

import json
from typing import Any, Optional

from dashboard.backend.scenarios import ScenarioRunOutput
from shar.detector import ClassificationResult
from shar.models import (
    AttemptRecord,
    Diagnosis,
    DiagnosticContext,
    RecoveryDecision,
    RecoveryResult,
    Task,
    TaskResult,
    VerificationResult,
)
from shar.security import sanitize_structured_value


def serialize_task_config(task: Task) -> dict[str, Any]:
    """Serializes Task safety and policy configuration without exposing callables."""
    return {
        "name": task.name,
        "kwargs": sanitize_structured_value(task.kwargs),
        "is_idempotent": task.is_idempotent,
        "safe_to_retry_on_timeout": task.safe_to_retry_on_timeout,
        "max_retries": task.max_retries,
        "timeout_seconds": task.timeout_seconds,
        "recovery_budget_seconds": task.recovery_budget_seconds,
        "backoff_base_delay": task.backoff_base_delay,
        "backoff_factor": task.backoff_factor,
        "backoff_max_delay": task.backoff_max_delay,
        "jitter": task.jitter,
        "has_validator": task.validator is not None,
        "has_verifier": task.verifier is not None,
        "fallback_task_name": task.fallback.name if task.fallback is not None else None,
        "metadata": sanitize_structured_value(task.metadata),
    }


def serialize_diagnostic_context(ctx: DiagnosticContext) -> dict[str, Any]:
    """Serializes DiagnosticContext cleanly."""
    return {
        "exception_type": ctx.exception_type,
        "exception_message": ctx.exception_message,
        "failure_type": ctx.failure_type.value,
        "task_name": ctx.task_name,
        "timeout_seconds": ctx.timeout_seconds,
        "execution_time_ms": round(ctx.execution_time_ms, 3),
        "has_traceback": ctx.has_traceback,
        "has_validator": ctx.has_validator,
    }


def serialize_task_result(result: TaskResult) -> dict[str, Any]:
    """Serializes TaskResult cleanly."""
    return {
        "task_name": result.task_name,
        "outcome": result.outcome.value,
        "is_success": result.is_success,
        "output": sanitize_structured_value(result.output),
        "failure_type": result.failure_type.value,
        "exception_type": result.exception_type,
        "exception_message": result.exception_message,
        "execution_time_ms": round(result.execution_time_ms, 3),
        "correlation_id": result.correlation_id,
    }


def serialize_classification(
    classification: Optional[ClassificationResult],
) -> Optional[dict[str, Any]]:
    """Serializes ClassificationResult if present."""
    if classification is None:
        return None
    return {
        "category": classification.category.value,
        "is_retryable": classification.is_retryable,
        "failure_type": classification.failure_type.value,
        "context": serialize_diagnostic_context(classification.context),
    }


def serialize_diagnosis(diagnosis: Optional[Diagnosis]) -> Optional[dict[str, Any]]:
    """Serializes Diagnosis if present."""
    if diagnosis is None:
        return None
    return {
        "failure_type": diagnosis.failure_type.value,
        "category": diagnosis.category.value,
        "is_retryable": diagnosis.is_retryable,
        "root_cause": diagnosis.root_cause,
        "description": diagnosis.description,
        "confidence": diagnosis.confidence.value,
        "missing_info": list(diagnosis.missing_info),
        "correlation_id": diagnosis.correlation_id,
        "context": serialize_diagnostic_context(diagnosis.context),
    }


def serialize_decision(
    decision: Optional[RecoveryDecision],
) -> Optional[dict[str, Any]]:
    """Serializes RecoveryDecision if present."""
    if decision is None:
        return None
    return {
        "action": decision.action.value,
        "reason": decision.reason,
        "delay_seconds": decision.delay_seconds,
        "is_safe_to_retry": decision.is_safe_to_retry,
        "budget_exhausted": decision.budget_exhausted,
        "backoff_exceeded_budget": decision.backoff_exceeded_budget,
        "suggested_task_name": (
            decision.suggested_task.name
            if decision.suggested_task is not None
            else None
        ),
    }


def serialize_attempt(attempt: AttemptRecord) -> dict[str, Any]:
    """Serializes a single AttemptRecord."""
    return {
        "attempt_number": attempt.attempt_number,
        "task_name": attempt.task_name,
        "elapsed_ms": round(attempt.elapsed_ms, 3),
        "task_result": serialize_task_result(attempt.task_result),
        "classification": serialize_classification(attempt.classification),
        "diagnosis": serialize_diagnosis(attempt.diagnosis),
        "decision": serialize_decision(attempt.decision),
    }


def serialize_verification(
    verification: Optional[VerificationResult],
) -> Optional[dict[str, Any]]:
    """Serializes VerificationResult if present."""
    if verification is None:
        return None
    return {
        "status": verification.status.value,
        "is_verified": verification.is_verified,
        "reason": verification.reason,
        "verifier_name": verification.verifier_name,
        "error": verification.error,
        "correlation_id": verification.correlation_id,
    }


def serialize_recovery_result(result: RecoveryResult) -> dict[str, Any]:
    """Serializes the complete RecoveryResult envelope."""
    return {
        "task_name": result.task_name,
        "status": result.status.value,
        "is_success": result.is_success,
        "is_verified": result.is_verified,
        "total_attempts": result.total_attempts,
        "total_elapsed_ms": round(result.total_elapsed_ms, 3),
        "correlation_id": result.correlation_id,
        "final_result": serialize_task_result(result.final_result),
        "final_diagnosis": serialize_diagnosis(result.final_diagnosis),
        "verification": serialize_verification(result.verification),
        "attempts": [serialize_attempt(a) for a in result.attempts],
    }


def parse_json_logs(raw_json_logs: str) -> list[dict[str, Any]]:
    """Parses line-delimited JSON logs emitted by shar.logger.JsonFormatter."""
    entries: list[dict[str, Any]] = []
    for line in raw_json_logs.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        entries.append(json.loads(stripped))
    return entries


def serialize_scenario_run(run_output: ScenarioRunOutput) -> dict[str, Any]:
    """Serializes a complete scenario run, distinguishing demo config from real output."""
    return {
        "source": "real_shar_runtime",
        "scenario": run_output.scenario.to_metadata(),
        "task_config": serialize_task_config(run_output.task),
        "recovery_result": serialize_recovery_result(run_output.recovery_result),
        "logs": parse_json_logs(run_output.raw_json_logs),
    }
