"""LangGraph agent loop for observe, plan, act, and verify."""

import time
from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph

from actions.desktop import AbortedError, execute
from actions.verify import screen_changed
from brain.planner import plan
from config import MAX_STEPS
from safety.gate import build_prompt, confirm_with_user, needs_confirmation
from safety.killswitch import is_aborted
from safety.log import log_action
from schema import Action, Observation, StepRecord
from vision.marks import observe
from voice.tts import speak

Status = Literal["running", "done", "failed", "aborted", "cancelled", "needs_user"]
TERMINAL = {"done", "failed", "aborted", "cancelled", "needs_user"}

# Seconds to let the page react (load, animate) before verifying an action.
SETTLE_SECONDS = 1.0
# Each loop step runs 4 graph nodes; leave plenty of headroom over MAX_STEPS.
RECURSION_LIMIT = MAX_STEPS * 6 + 10


class GraphState(TypedDict, total=False):
    """Typed state passed through the LangGraph agent loop."""

    goal: str
    history: list[StepRecord]
    observation: Observation | None
    action: Action | None
    step_count: int
    retry_count: int
    status: Status
    stage_latency_ms: dict[str, int]
    final_message: str


def _check_aborted(state: GraphState) -> bool:
    """Set aborted status when the application kill switch is active."""
    if is_aborted():
        state["status"] = "aborted"
        return True
    return False


def observe_node(state: GraphState) -> GraphState:
    """Capture and annotate the current screen (first step only)."""
    if _check_aborted(state):
        return state

    started = time.perf_counter()
    state["observation"] = observe()
    state.setdefault("stage_latency_ms", {})["observe"] = round(
        (time.perf_counter() - started) * 1000
    )
    return state


def plan_node(state: GraphState) -> GraphState:
    """Choose the next action from the current observation."""
    if _check_aborted(state):
        return state

    observation = state.get("observation")
    if observation is None:
        state["status"] = "failed"
        return state

    started = time.perf_counter()
    action = plan(state["goal"], observation, state.get("history", []))
    state["action"] = action
    state.setdefault("stage_latency_ms", {})["plan"] = round(
        (time.perf_counter() - started) * 1000
    )
    return state


def safety_gate_node(state: GraphState) -> GraphState:
    """Ask for confirmation before executing sensitive actions."""
    if _check_aborted(state):
        return state

    action = state.get("action")
    if action is None:
        state["status"] = "failed"
        return state

    if needs_confirmation(action, state.get("observation")):
        prompt = build_prompt(action, state.get("observation"))
        if not confirm_with_user(prompt):
            state["status"] = "cancelled"
            log_action(
                state.get("step_count", 0) + 1,
                action,
                False,
                dict(state.get("stage_latency_ms", {})),
            )
    return state


def act_node(state: GraphState) -> GraphState:
    """Execute the planned action and advance the step count."""
    if _check_aborted(state):
        return state

    observation = state.get("observation")
    action = state.get("action")
    if observation is None or action is None:
        state["status"] = "failed"
        return state

    started = time.perf_counter()
    success = False

    if action.action == "done" or action.goal_complete:
        success = True
        state["status"] = "done"
        state["final_message"] = action.text or ""
    elif action.action == "ask_user":
        success = True
        state["status"] = "needs_user"
        state["final_message"] = action.text or action.thought
    else:
        # Narrate while acting, so the user hears what is happening.
        if action.thought:
            speak(action.thought, blocking=False)
        try:
            success = execute(action, observation)
        except AbortedError:
            state["status"] = "aborted"
            return state

    state["step_count"] = state.get("step_count", 0) + 1
    state.setdefault("stage_latency_ms", {})["act"] = round(
        (time.perf_counter() - started) * 1000
    )

    record = StepRecord(
        step=state["step_count"],
        action=action,
        success=success,
        latency_ms=dict(state.get("stage_latency_ms", {})),
    )
    state.setdefault("history", []).append(record)
    log_action(record.step, record.action, record.success, record.latency_ms)

    if state.get("status") not in TERMINAL and state["step_count"] >= MAX_STEPS:
        state["status"] = "failed"
    return state


def _repeating(history: list[StepRecord]) -> bool:
    """Return whether the last three actions were identical."""
    recent = history[-3:]
    if len(recent) < 3:
        return False
    signatures = {
        (record.action.action, record.action.target_id, record.action.text)
        for record in recent
    }
    return len(signatures) == 1


def verify_node(state: GraphState) -> GraphState:
    """Re-capture after the action, check that something changed, update status."""
    if _check_aborted(state) or state.get("status") in TERMINAL:
        return state

    before = state.get("observation")
    started = time.perf_counter()
    time.sleep(SETTLE_SECONDS)
    after_observation = observe()
    # The fresh observation is reused by the next plan step (no second capture).
    state["observation"] = after_observation
    state.setdefault("stage_latency_ms", {})["verify"] = round(
        (time.perf_counter() - started) * 1000
    )

    changed = True
    if before is not None:
        try:
            from PIL import Image

            with Image.open(before.image_path) as before_file:
                with Image.open(after_observation.image_path) as after_file:
                    changed = screen_changed(before_file.convert("RGB"), after_file.convert("RGB"))
        except OSError:
            changed = True

    if changed:
        state["retry_count"] = 0
    else:
        state["retry_count"] = state.get("retry_count", 0) + 1
        if state["retry_count"] >= 2:
            state["status"] = "failed"

    if _repeating(state.get("history", [])):
        state["status"] = "failed"
    return state


def _route_after_verify(state: GraphState) -> Literal["plan", "done"]:
    """Route back to planning or stop for a terminal state."""
    if state.get("status") in TERMINAL:
        return "done"
    return "plan"


def _route_after_gate(state: GraphState) -> Literal["act", "done"]:
    """Skip acting when the gate cancelled or the kill switch fired."""
    return "done" if state.get("status") in TERMINAL else "act"


def create_agent_graph():
    """Build and compile the agent state graph."""
    builder = StateGraph(GraphState)
    builder.add_node("observe", observe_node)
    builder.add_node("plan", plan_node)
    builder.add_node("safety_gate", safety_gate_node)
    builder.add_node("act", act_node)
    builder.add_node("verify", verify_node)

    builder.set_entry_point("observe")
    builder.add_edge("observe", "plan")
    builder.add_edge("plan", "safety_gate")
    builder.add_conditional_edges("safety_gate", _route_after_gate, {"act": "act", "done": END})
    builder.add_edge("act", "verify")
    builder.add_conditional_edges("verify", _route_after_verify, {"plan": "plan", "done": END})

    return builder.compile()


agent_graph = create_agent_graph()
