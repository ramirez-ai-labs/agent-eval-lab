# Learning objectives

What learners should be able to *do* after each part of the workshop. Every objective has a matching knowledge check in [ASSESSMENT.md](ASSESSMENT.md). The current lab is a guided inspection and evaluation of a working agent; learners do not need to implement the agent from scratch.

## Course outcomes

By the end, learners can:

1. **Build** an agent with tools, a handoff, a guardrail, and tracing using the OpenAI Agents SDK.
2. **Explain** why answer-only evals miss agent failures, and point to the trace evidence.
3. **Write** trace-based checks for tool choice, handoffs, and guardrails, plus retrieval and groundedness checks.
4. **Gate** changes in CI, including changes made by a coding agent like Codex.
5. **Apply** the same process to their own agent.

## Lab 1 — Build the agent (20 min)

| # | Objective | Outcome |
|---|---|---|
| 1.1 | Identify the retrieval and ratio tools and explain when each is used | 1 |
| 1.2 | Trace a risk question through the handoff and identify the investment-advice guardrail | 1 |
| 1.3 | Find the tool call and result in a trace, then connect them to the final answer | 1, 2 |

## Lab 2 — Evaluate it and find the failure (25 min)

| # | Objective | Outcome |
|---|---|---|
| 2.1 | Replay the committed trace and read the per-check report | 3 |
| 2.2 | Plant `math-in-head`, then explain why numeric accuracy passes while tool-choice fails | 2, 3 |
| 2.3 | Match a requirement in `scenario/TASK.md` to its check in `evals/checks.py` | 3 |

## Lab 3 — A coding agent changes it; the evals measure it (20 min)

| # | Objective | Outcome |
|---|---|---|
| 3.1 | Inspect the CI workflow and explain how the mock track makes the gate repeatable | 4 |
| 3.2 | Explain why a guardrail failure blocks a merge even when the overall pass rate went up | 4 |

## Take-home — Apply it to your own agent

| # | Objective | Outcome |
|---|---|---|
| T.1 | Write a short task spec for your own agent: tools, handoffs, refusal rules | 5 |
| T.2 | Write three checks for it, including at least one trace check | 3, 5 |
| T.3 | Run them in CI with a guardrail hard-fail | 4, 5 |
