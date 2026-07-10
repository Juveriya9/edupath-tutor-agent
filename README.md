# EduPath — Adaptive Personalized Tutor Agent

**SDG 4: Quality Education**

## 📁 Submission contents

| Deliverable | File |
|---|---|
| 🧠 LangGraph agent (code) | [`tutor_agent.py`](./tutor_agent.py) |
| 📦 Dependencies | [`requirements.txt`](./requirements.txt) |
| 📄 Concept note | [`EduPath_Concept_Note.docx`](./EduPath_Concept_Note.docx) |
| 📊 Lean Canvas + pitch deck | [`EduPath_LeanCanvas_and_Deck.pptx`](./EduPath_LeanCanvas_and_Deck.pptx) |


An AI agent, built with **LangGraph**, that diagnoses a learner's knowledge
gaps, teaches a personalized micro-lesson, quizzes them, and — this is the
core idea — **loops back and re-teaches** the specific weak spots until the
learner reaches mastery, instead of serving everyone the same static content.

## Why this matters (SDG 4 alignment)

One-size-fits-all content is a major barrier to quality education,
especially where 1:1 tutoring is unaffordable. EduPath gives every learner a
free, infinitely-patient tutor that adapts in real time to *their* gaps.

## Architecture

```
START
  → assess_learner      (diagnostic quiz)
  → identify_gaps        (LLM finds level + specific weak sub-topics)
  → curate_lesson        (LLM writes a personalized micro-lesson)
  → generate_quiz        (LLM writes fresh questions on that lesson)
  → evaluate_quiz        (LLM grades + scores mastery %)
  → [conditional edge]
        mastered OR max attempts  → END
        else                       → back to curate_lesson (re-teach)
```

This is a genuine **cyclic graph** (not a single prompt-response), which is
why LangGraph — rather than a plain LangChain chain — is the right tool: the
agent has state that persists and evolves across a multi-step loop.

## Files

| File | Purpose |
|---|---|
| `tutor_agent.py` | Full LangGraph implementation + runnable demo |
| `requirements.txt` | Python dependencies |
| `EduPath_Concept_Note.docx` | 2-page concept note for submission |
| `EduPath_LeanCanvas_and_Deck.pptx` | Lean Canvas + full pitch deck |

## Setup

```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
python tutor_agent.py
```

## Extending it

- Swap `assess_learner`'s hard-coded diagnostic for a real form (Google Form, Typeform, or a simple web UI) that feeds answers into the graph's initial state.
- Add a `persist_progress` node writing to a database so learners can resume across sessions.
- Add a router node at the very start that lets the same graph teach *any* subject, not just one hard-coded topic.
