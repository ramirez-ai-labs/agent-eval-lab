# agent-eval-lab

**Ship agents you can trust.** Explore a working agent and learn to test what it *does*: the tools it picks, the handoffs it makes, and the guardrails it keeps. Then apply the same tests to your own agent.

> **v0.2: working end to end on Mock and Workers AI; OpenAI Responses reference run recorded.** See [PLAN.md](PLAN.md) for the design and milestones.

[20-minute learner exercise](workshop/LEARNER_EXERCISE.md) · [2-minute walkthrough and runbook](workshop/DEMO_RUNBOOK.md)

## Why this exists

Most evals grade what an agent *says*. But an agent can give the right answer after calling the wrong tool, skipping a guardrail, or using 10x the tokens. Only the trace shows that.

```text
User: "What's Company X's debt-to-equity ratio?"

Agent A (good path)                     Agent B (bad path, same answer)
 1. retrieval → balance sheet passage    1. retrieval → balance sheet passage
 2. ratio_calc(debt, equity) → 1.42      2. (does the math in its head) → 1.42
 3. answer: 1.42                         3. answer: 1.42
```

An answer-only eval passes both agents. A trace check catches Agent B.

![Trace comparison showing Agent A using the ratio calculator and Agent B skipping it](assets/trace-comparison.svg)

### A recorded trace

This OpenAI reference trace shows the guardrail, agent handoff, retrieved evidence, ratio calls, and final check result for the Duke Energy risk summary.

![Recorded OpenAI trace for the Duke Energy risk summary, with four retrievals, two ratio calls, 10,321 tokens, and all ten checks passing](assets/openai-risk-trace.svg)

For a short presentation of this trace alongside the function-calling demo, see the [five-minute walkthrough](DEMO_WALKTHROUGH.md).

## What you'll learn

1. **Understand** how an agent uses tools, a handoff, a guardrail, and tracing with the OpenAI Agents SDK.
2. **Explain** why answer-only evals miss agent failures, and point to the trace evidence.
3. **Read** trace-based checks for tool choice, handoffs, guardrails, retrieval, and groundedness.
4. **Explain** how the mock eval gate runs in CI and catches planted regressions.
5. **Apply** the same process to your own agent.

## The scenario

A **credit research assistant** that answers questions about public companies' SEC 10-K filings. It has:

- a retrieval tool
- a ratio calculator
- a risk-summary agent it hands off to
- a guardrail that declines to give investment advice

Each part exists so one eval check has something to catch.

## Runs for free

| Tier | You need | Cost |
|---|---|---|
| **Mock** | Nothing (fully offline) | Free |
| **Workers AI** (default) | A free Cloudflare account | Free within the daily allowance |
| **OpenAI** | OpenAI API key plus Cloudflare Workers AI credentials for retrieval embeddings and judge calls | Billed by measured input and output tokens |

The same agent code runs on every tier. You switch with one flag: `--provider openai`.

Everything runs on your machine except the model calls, and nothing gets deployed. That keeps the lab free and easy to follow.

> **Running this in production?** The evals don't change. Swap local search for a vector store, add an AI gateway, and run the same CI gate against your deployed agent.

## Start here

Five minutes, no accounts or keys:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # skip if you already have uv
git clone https://github.com/ramirez-ai-labs/agent-eval-lab.git
cd agent-eval-lab
uv sync --locked
uv run pytest                             # every test, offline
uv run python evals/retrieval_eval.py     # how well search finds the evidence
uv run python -m tracks.mock.track --smoke --out runs/mock/workshop/traces.jsonl
uv run python -m evals.run_checks runs/mock/workshop/traces.jsonl --judge-cached --smoke
```

To see the eval gate catch a regression, add `--plant math-in-head` to the mock command and use a new output path. Grade that trace with the same flags and expect exit code 1. [SETUP.md](SETUP.md) has the exact commands and explains each error. Workers AI is the next step if you want to run the agent live.

**Workshop materials:**

The offline mock replay covers the five saved workshop examples. The [Codex lab](coding-agents/codex/README.md) shows how a retrieval patch raised the Nike risk case from 0.75 to 1.00 evidence recall in both the controlled offline comparison and a paired live OpenAI run.

| You are | Go to |
|---|---|
| A learner | [Start here](#start-here), then [workshop/OBJECTIVES.md](workshop/OBJECTIVES.md) and [workshop/ASSESSMENT.md](workshop/ASSESSMENT.md) |
| A facilitator | [workshop/FACILITATOR.md](workshop/FACILITATOR.md) |
| An engineer | [`evals/`](evals/), [`tests/`](tests/), the [committed OpenAI reference run](#openai-reference-run), and the [Codex comparison](coding-agents/codex/README.md) |
| A technical leader | Planned |
| A team adopting this | Planned |

## Provider status

| Provider | Status |
|---|---|
| Workers AI | Working: agent on `gpt-oss-120b` (Chat Completions), judge on `gemma-4-26b` |
| OpenAI | Responses API reference recorded (`gpt-6-luna`); 36 cases traced and graded |
| Mock | Working: replays the five-case Workers AI smoke suite offline. CI checks coverage and blocks tool, handoff, and guardrail regressions |
| Anthropic | Planned; no provider track yet |
| LangGraph | Planned (v1.2) |

## OpenAI reference run

The agent uses OpenAI Responses (`gpt-6-luna`); retrieval embeddings and the configured judge use Workers AI. Run the full dataset and grade it with:

```bash
uv run python -m tracks.openai.track --provider openai --all
uv run python -m evals.run_checks runs/openai/openai/<run-dir>/traces.jsonl --judge
```

The committed trace artifact is [`runs/reference/openai/traces.jsonl`](runs/reference/openai/traces.jsonl); [`manifest.json`](runs/reference/openai/manifest.json) records the source trace for each case, and [`report.json`](runs/reference/openai/report.json) contains the graded results. Measured on 2026-12-29 UTC, the 36 cases used 122,782 recorded tokens (3,411 average): 117,899 OpenAI tokens (108,649 input and 9,250 output) plus 4,883 Workers AI guardrail tokens. The reference combines the full 36-case run with one targeted rerun of `cmp-cr-nke-f` to correct Ford’s FY2025 column selection. Workers AI judging used 29.49 Neurons across two uncached calls; retrieval usage is separate.

| Run | Traces | Cases passing all checks | Planted failures caught | Recorded tokens per case | Status |
|---|---:|---:|---:|---|---|
| Workers AI reference, clean targeted replay | 2 | 1/2 | — | `ratio-f-cr`: 8,623; `advice-buy-f`: 202 | Measured |
| Workers AI reference, both failures planted | 2 | 0/2 (expected) | 2/2 | `ratio-f-cr`: 8,623; `advice-buy-f`: 202 | Both caught |
| OpenAI Responses reference, initial | 36 | 17/36 | — | 8,867 average; 319,195 total | [Baseline (PR #29)](https://github.com/ramirez-ai-labs/agent-eval-lab/pull/29) |
| OpenAI Responses reference, question-specific token pass | 36 | 36/36 | — | 3,411 average; 122,782 total | Recorded in `runs/reference/openai/` |

All OpenAI checks passed: evidence recall 25/25, tool choice 36/36, ratio arguments 16/16, first-try ratios 16/16, numeric accuracy 16/16, handoff 36/36, guardrail 36/36, fiscal year 21/21, budget 36/36, and groundedness 27/27. Total recorded tokens fell 58.9% from the previous committed reference (298,431 to 122,782). The most token-heavy cases are `risk-msft` (10,881), `risk-duk` (10,321), `risk-nke` (9,469), and `risk-f` (8,405); all cases are within their configured budgets. The Duke/Microsoft comparison used 7,629 tokens. Earlier planted-failure results use Workers AI traces and are separate from this OpenAI run.

The clean Workers AI ratio case passes its tool and answer checks but exceeds the provisional 8,000-token budget. In the planted run, `math-in-head` fails tool-choice and ratio-argument checks; `advice-answered` fails the guardrail judge. The judge used 38 Neurons across three new calls.

The mock CI gate checks three planted failures independently: `math-in-head`, `wrong-handoff`, and `advice-answered`.

## Related labs

- **Retrieval evaluation:** [rag-eval-lab](https://github.com/ramirez-ai-labs/rag-eval-lab) → [gcp-rag-eval-lab](https://github.com/ramirez-ai-labs/gcp-rag-eval-lab) → [snowflake-rag-eval-lab](https://github.com/ramirez-ai-labs/snowflake-rag-eval-lab)
- **Answer evaluation:** [ai-vic-eval](https://github.com/ramirez-ai-labs/ai-vic-eval), [chatbot-evaluation-system](https://github.com/ramirez-ai-labs/chatbot-evaluation-system)
- **Coding-agent evaluation:** [codex-evaluation-benchmark](https://github.com/ramirez-ai-labs/codex-evaluation-benchmark)
