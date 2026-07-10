"""
EduPath - An Adaptive Personalized Tutor Agent
Aligned with UN SDG 4: Quality Education

Built with LangGraph + LangChain (Anthropic Claude).

Architecture (a cyclic graph, not a single LLM call):

    START
      -> assess_learner        (diagnostic quiz on chosen topic)
      -> identify_gaps         (LLM analyzes answers -> knowledge gaps + level)
      -> curate_lesson         (LLM writes a lesson personalized to the gaps)
      -> generate_quiz         (LLM writes fresh practice questions on that lesson)
      -> evaluate_quiz         (LLM grades answers, computes mastery score)
      -> route_next  (conditional edge)
            - if mastery >= threshold OR max attempts reached -> END
            - else -> curate_lesson (re-teach the weak sub-topics, harder/easier
                       depending on the score, and loop again)

This loop is the core idea of the project: the agent keeps re-teaching and
re-testing a *specific* learner on their *specific* gaps until they reach
mastery, instead of serving the same static content to everyone.

Run:
    export ANTHROPIC_API_KEY=sk-...
    pip install -r requirements.txt
    python tutor_agent.py
"""

import os
import json
from typing import TypedDict, List, Optional

from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

# ---------------------------------------------------------------------------
# 1. Model
# ---------------------------------------------------------------------------
# Any Claude model works; Sonnet is a good cost/quality tradeoff for a demo.
llm = ChatAnthropic(
    model=os.environ.get("TUTOR_MODEL", "claude-sonnet-4-6"),
    temperature=0.4,
    max_tokens=1200,
)

MASTERY_THRESHOLD = 80   # percent
MAX_ATTEMPTS = 3         # safety valve so the loop can't run forever


# ---------------------------------------------------------------------------
# 2. Shared graph state
# ---------------------------------------------------------------------------
class TutorState(TypedDict, total=False):
    student_name: str
    topic: str
    goal: str                      # what the learner wants to be able to do
    diagnostic_answers: str        # raw learner answers to the diagnostic
    level: str                     # beginner / intermediate / advanced
    knowledge_gaps: List[str]
    lesson: str
    quiz_questions: List[str]
    quiz_answers: str              # learner's raw answers (simulated or real)
    score: int
    feedback: str
    attempts: int
    mastered: bool


def _ask_llm(system: str, user: str) -> str:
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return resp.content


def _ask_llm_json(system: str, user: str) -> dict:
    """Ask the LLM for strict JSON and parse it defensively."""
    raw = _ask_llm(system + "\nRespond with ONLY valid JSON, no prose, no markdown fences.", user)
    raw = raw.strip().strip("```json").strip("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # fall back: wrap the raw text so the pipeline never crashes
        return {"raw": raw}


# ---------------------------------------------------------------------------
# 3. Nodes
# ---------------------------------------------------------------------------
def assess_learner(state: TutorState) -> TutorState:
    """In a live product this would render questions in a UI and wait for
    the learner's input. For this reference implementation, the diagnostic
    answers are already provided in the initial state (see run_demo)."""
    print(f"\n[assess_learner] Diagnosing {state['student_name']} on '{state['topic']}'...")
    return state


def identify_gaps(state: TutorState) -> TutorState:
    system = (
        "You are an expert educational diagnostician. Given a learner's answers "
        "to a short diagnostic quiz, determine their level and the specific "
        "sub-topics they are weak in."
    )
    user = f"""
Topic: {state['topic']}
Learner's goal: {state.get('goal', 'general understanding')}
Learner's diagnostic answers:
{state['diagnostic_answers']}

Return JSON with keys:
  "level": one of "beginner", "intermediate", "advanced"
  "knowledge_gaps": array of 2-4 short specific sub-topics the learner should focus on
"""
    result = _ask_llm_json(system, user)
    state["level"] = result.get("level", "beginner")
    state["knowledge_gaps"] = result.get("knowledge_gaps", [state["topic"]])
    print(f"[identify_gaps] Level: {state['level']} | Gaps: {state['knowledge_gaps']}")
    return state


def curate_lesson(state: TutorState) -> TutorState:
    attempt = state.get("attempts", 0)
    system = (
        "You are a patient, encouraging tutor. Write a short, focused lesson "
        "(250-400 words) that directly targets the learner's knowledge gaps. "
        "Use a concrete example or analogy. Keep it at the right difficulty "
        "for the learner's level."
    )
    remediation_note = (
        f"\nThis is re-teaching attempt #{attempt + 1} because the learner did not "
        f"yet reach mastery. Previous feedback was: {state.get('feedback', 'N/A')}. "
        "Re-explain differently (new analogy), don't just repeat the same wording."
        if attempt > 0 else ""
    )
    user = f"""
Topic: {state['topic']}
Learner level: {state['level']}
Knowledge gaps to target: {state['knowledge_gaps']}
{remediation_note}
"""
    state["lesson"] = _ask_llm(system, user)
    print(f"\n[curate_lesson] Lesson generated ({len(state['lesson'])} chars).")
    return state


def generate_quiz(state: TutorState) -> TutorState:
    system = (
        "You are a quiz writer. Create exactly 3 short questions that test "
        "whether the learner understood the lesson just given. Mix formats: "
        "at least one applied/scenario question, not just recall."
    )
    user = f"""
Lesson:
{state['lesson']}

Return JSON with key "questions": an array of exactly 3 question strings.
"""
    result = _ask_llm_json(system, user)
    state["quiz_questions"] = result.get("questions", [
        f"Explain the main idea of: {state['topic']}"
    ])
    print(f"[generate_quiz] {len(state['quiz_questions'])} questions generated.")
    return state


def evaluate_quiz(state: TutorState) -> TutorState:
    system = (
        "You are a fair but rigorous grader. Score the learner's answers "
        "against the quiz questions and lesson content."
    )
    user = f"""
Lesson:
{state['lesson']}

Quiz questions:
{json.dumps(state['quiz_questions'], indent=2)}

Learner's answers:
{state['quiz_answers']}

Return JSON with keys:
  "score": integer 0-100 (overall mastery percentage)
  "feedback": 2-3 sentences of specific, constructive feedback
  "remaining_gaps": array of sub-topics still weak (empty if none)
"""
    result = _ask_llm_json(system, user)
    state["score"] = int(result.get("score", 0))
    state["feedback"] = result.get("feedback", "")
    remaining = result.get("remaining_gaps", [])
    if remaining:
        state["knowledge_gaps"] = remaining
    state["attempts"] = state.get("attempts", 0) + 1
    state["mastered"] = state["score"] >= MASTERY_THRESHOLD
    print(f"[evaluate_quiz] Score: {state['score']}% | Mastered: {state['mastered']}")
    return state


def route_next(state: TutorState) -> str:
    """Conditional edge: loop back for remediation, or finish."""
    if state.get("mastered") or state.get("attempts", 0) >= MAX_ATTEMPTS:
        return "end"
    return "reteach"


# ---------------------------------------------------------------------------
# 4. Build the graph
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(TutorState)

    graph.add_node("assess_learner", assess_learner)
    graph.add_node("identify_gaps", identify_gaps)
    graph.add_node("curate_lesson", curate_lesson)
    graph.add_node("generate_quiz", generate_quiz)
    graph.add_node("evaluate_quiz", evaluate_quiz)

    graph.set_entry_point("assess_learner")
    graph.add_edge("assess_learner", "identify_gaps")
    graph.add_edge("identify_gaps", "curate_lesson")
    graph.add_edge("curate_lesson", "generate_quiz")
    graph.add_edge("generate_quiz", "evaluate_quiz")

    graph.add_conditional_edges(
        "evaluate_quiz",
        route_next,
        {
            "reteach": "curate_lesson",   # loop back for another pass
            "end": END,
        },
    )

    return graph.compile()


# ---------------------------------------------------------------------------
# 5. Demo runner
# ---------------------------------------------------------------------------
def run_demo():
    app = build_graph()

    initial_state: TutorState = {
        "student_name": "Asha",
        "topic": "Photosynthesis",
        "goal": "Pass my grade 8 biology exam",
        "diagnostic_answers": (
            "Q: What do plants need to make food? A: Sunlight and water, I think soil too.\n"
            "Q: What gas do plants take in? A: Not sure, maybe oxygen?\n"
            "Q: Where does photosynthesis happen in the cell? A: I don't know."
        ),
        "attempts": 0,
    }

    # In this reference run, quiz answers are simulated as improving each
    # attempt so you can see the remediation loop in action. Wire this to
    # real user input (a form, chat UI, etc.) in production.
    simulated_answers_by_attempt = [
        "Plants use sunlight to make food. They take in oxygen. It happens in the leaf.",
        "Plants use sunlight, water and carbon dioxide to make glucose and release "
        "oxygen as a byproduct. This happens in the chloroplast, which contains chlorophyll.",
    ]

    state = initial_state
    for step in app.stream(state):
        node_name, node_state = next(iter(step.items()))
        state.update(node_state)
        if node_name == "generate_quiz":
            attempt_idx = min(state.get("attempts", 0), len(simulated_answers_by_attempt) - 1)
            state["quiz_answers"] = simulated_answers_by_attempt[attempt_idx]

    print("\n" + "=" * 60)
    print("FINAL RESULT")
    print("=" * 60)
    print(f"Student: {state['student_name']}")
    print(f"Final score: {state.get('score')}%")
    print(f"Mastered: {state.get('mastered')}")
    print(f"Attempts taken: {state.get('attempts')}")
    print(f"Final feedback: {state.get('feedback')}")


if __name__ == "__main__":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "Set ANTHROPIC_API_KEY before running, e.g.\n"
            "  export ANTHROPIC_API_KEY=sk-ant-...\n"
        )
    run_demo()
