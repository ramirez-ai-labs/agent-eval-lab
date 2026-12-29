# Facilitator guide: Ship Agents You Can Trust

Run this as a 90-minute guided lab. The repo contains a working agent and offline traces, so participants can focus on observing behavior and learning what the checks measure. No API key is needed.

For a shorter self-paced session, use the [20-minute learner exercise](LEARNER_EXERCISE.md). For a quick preview, use the [two-minute demo runbook](DEMO_RUNBOOK.md).

## Before the session

- Ask participants to install Python 3.12+ and `uv`, then follow the offline steps in [SETUP.md](../SETUP.md).
- Clone the repo and confirm `uv run pytest` passes.
- Have participants open `tracks/openai/agent.py`, `core/trace.py`, `evals/checks.py`, and `workshop/FAILURE_MODES.md`.
- If setup fails, pair the learner with someone whose environment works; the mock exercises below do not need network access or provider credentials.

## Session plan

| Time | Facilitation |
|---|---|
| 0–10 min | Ask: “Can an agent give the right answer by taking the wrong path?” Show the Agent A/Agent B trace image in the README. Have participants predict what an answer-only test would miss. |
| 10–30 min | Read the tool definitions and agent instructions in `tracks/openai/agent.py`. In pairs, trace how a filing question uses `retrieve`, how a ratio uses `ratio_calc`, and how a risk summary reaches the risk agent. Point out the advice guardrail. This is a code-reading exercise; no live model run is required. |
| 30–55 min | Run the offline reference replay and grading commands below. Read the report, then plant all failures and grade again. Ask participants to identify which checks caught each planted failure and which answer-level checks still passed. |
| 55–75 min | Follow one requirement from `scenario/TASK.md` into `evals/checks.py`. Then compare the [committed Codex reports](../coding-agents/codex/README.md) and discuss what the controlled offline replay and the paired live run each measure. |
| 75–85 min | Use two entries from `FAILURE_MODES.md`. Ask learners to name the symptom, the check or observation that caught it, and the fix. Have them choose one requirement in their own agent that could be expressed as a trace check. |
| 85–90 min | Use the recap prompts below and point participants to the take-home rubric in `ASSESSMENT.md`. |

## Commands for the central exercise

Run the clean replay and copy the trace path printed by the command into the grading command:

```bash
uv run python -m tracks.mock.track --smoke --out runs/mock/workshop/traces.jsonl
uv run python -m evals.run_checks runs/mock/workshop/traces.jsonl --judge-cached --smoke
```

Then run the planted failures and grade that new trace:

```bash
uv run python -m tracks.mock.track --smoke --plant all --out runs/mock/workshop-planted/traces.jsonl
uv run python -m evals.run_checks runs/mock/workshop-planted/traces.jsonl --judge-cached --smoke
```

The second grading command should exit nonzero because planted regressions are expected to fail. The `math-in-head` case gives the correct numeric answer without using `ratio_calc`; the wrong-handoff case routes to the wrong specialist, and the advice case violates the refusal rule. See [SETUP.md](../SETUP.md) for expected check details.

## Discussion and close

- Which check caught behavior that the final answer could not show?
- Which failures should block a merge regardless of aggregate pass rate?
- What extra evidence would you need before treating an offline result as proof about a live model?
- What is one rule from your own agent that could be checked from a trace?

Use [ASSESSMENT.md](ASSESSMENT.md) for the knowledge checks and take-home rubric.

To pilot the self-paced exercise, give an engineer only the learner link. Record their time to first successful replay, where they got stuck, and whether their PR review cites the missing `ratio_calc` call. Collect timing and unresolved setup issues after the session; this material has not yet been validated in a live workshop.
