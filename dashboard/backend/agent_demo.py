"""Fixed, read-only agent exercise. No browser supplied prompts, tools or credentials."""

from __future__ import annotations

from dashboard.backend.serializer import serialize_recovery_result
from shar.agent import Agent, AgentAction, AgentActionType, ScriptedPlanner
from shar.llm.planner import LLMPlanner
from shar.llm.provider import LLMProvider
from shar.orchestrator import RecoveryOrchestrator
from shar.security import sanitize_credentials
from shar.tools import ToolOrchestratorBridge, ToolParameter, ToolRegistry, ToolSpec

GOAL = (
    "Call read_inventory exactly once to read the number of items in batch 7. "
    "Then return only the integer count, with no other text."
)


def run_agent(provider: LLMProvider | None = None) -> dict:
    reads = 0
    verified_read = False

    def read_inventory(batch_id: int):
        nonlocal reads
        if batch_id != 7:
            raise ValueError("Only batch 7 is available")
        reads += 1
        if reads == 1:
            raise ConnectionError("Simulated inventory disconnect")
        return 24

    def check_inventory(value):
        nonlocal verified_read
        verified_read = type(value) is int and value == 24
        return verified_read

    def script(goal, tools, history):
        if not history:
            return AgentAction(
                AgentActionType.TOOL_CALL,
                tool_name="read_inventory",
                arguments={"batch_id": 7},
            )
        tool = history[-1].tool_result
        if not tool or not tool.is_verified:
            return AgentAction(AgentActionType.FAIL, output="Inventory read failed")
        return AgentAction(AgentActionType.FINISH, output=tool.output)

    permissions = frozenset({"inventory.read"})
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="read_inventory",
            description="Get the item count for the specified batch.",
            callable=read_inventory,
            parameters=(
                ToolParameter(name="batch_id", type=int, description="Batch number"),
            ),
            required_permissions=permissions,
            is_idempotent=True,
            is_read_only=True,
            max_retries=1,
            verifier=check_inventory,
        )
    )
    planner = (
        LLMPlanner(provider=provider, timeout_seconds=20, max_history_steps=3)
        if provider is not None
        else ScriptedPlanner(script)
    )
    with RecoveryOrchestrator() as orchestrator:
        agent = Agent(
            bridge=ToolOrchestratorBridge(registry, orchestrator),
            planner=planner,
            max_steps=3,
            max_tool_calls=1,
            goal_verifier=lambda value: verified_read and str(value).strip() == "24",
        )
        result = agent.run(goal=GOAL, caller_permissions=permissions)
    steps = []
    for step in result.steps:
        tool = step.tool_result
        steps.append(
            {
                "action": step.action.action_type.value,
                "tool": tool.tool_name if tool else None,
                "status": tool.status.value if tool else None,
                "recovery": (
                    serialize_recovery_result(tool.recovery_result)
                    if tool and tool.recovery_result
                    else None
                ),
            }
        )
    return {
        "goal": GOAL,
        "is_demonstration": True,
        "planner": provider.model_name if provider is not None else "Scripted",
        "status": result.status.value,
        "verified": result.is_verified,
        "steps": steps,
        "tool_calls": result.total_tool_calls,
        "elapsed_ms": round(result.total_elapsed_ms, 2),
        "output": sanitize_credentials(result.output)[:300]
        if result.output is not None
        else None,
        "error": "Agent stopped. Check the planner configuration and tool limits."
        if result.error
        else None,
    }
