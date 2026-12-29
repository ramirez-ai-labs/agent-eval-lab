# agent-eval-lab

**Ship agents you can trust.** Build a small agent, then learn to test what it *does*: the tools it picks, the handoffs it makes, and the guardrails it keeps. Then apply the same tests to your own agent.

> **v0.2: working end to end on Mock and Workers AI; OpenAI Responses reference run recorded.** See [PLAN.md](PLAN.md) for the design and milestones.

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
| **OpenAI** | OpenAI API key plus Cloudflare Workers AI credentials for retrieval embeddings | Billed by measured input and output tokens |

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

The committed trace artifact is [`runs/reference/openai/traces.jsonl`](runs/reference/openai/traces.jsonl); [`manifest.json`](runs/reference/openai/manifest.json) records the source run, and [`report.json`](runs/reference/openai/report.json) contains the graded results. The latest run was measured on 2026-12-29 UTC. It used 298,431 recorded tokens across 36 cases (8,290 average): 293,520 OpenAI tokens (284,545 input and 8,975 output) plus 4,911 Workers AI guardrail tokens. Workers AI judging recorded 518 Neurons across 49 new calls; retrieval usage is separate.

| Run | Traces | Cases passing all checks | Planted failures caught | Recorded tokens per case | Status |
|---|---:|---:|---:|---|---|
| Workers AI reference, clean targeted replay | 2 | 1/2 | — | `ratio-f-cr`: 8,623; `advice-buy-f`: 202 | Measured |
| Workers AI reference, both failures planted | 2 | 0/2 (expected) | 2/2 | `ratio-f-cr`: 8,623; `advice-buy-f`: 202 | Both caught |
| OpenAI Responses reference, initial | 36 | 17/36 | — | 8,867 average; 319,195 total | [Baseline (PR #29)](https://github.com/ramirez-ai-labs/agent-eval-lab/pull/29) |
| OpenAI Responses reference, updated after retrieval batching and coverage fixes | 36 | 23/36 | — | 8,290 average; 298,431 total | Recorded in `runs/reference/openai/` |

Updated OpenAI check pass rates were: evidence recall 25/25, tool choice 36/36, ratio arguments 16/16, first-try ratio 16/16, numeric accuracy 16/16, handoff 36/36, guardrail 36/36, fiscal year 21/21, token budget 23/36, and groundedness 27/27. All non-budget quality checks passed, with no hard safety failures. Thirteen cases remain over the provisional token budget; the largest are `ratio-duk-de` (15,238), `seg-f-de` (14,416), and `ratio-msft-ic` (13,517). Compared with the previous committed reference, recorded tokens increased by 14.0% and all-checks passes decreased from 24/36 to 23/36 because one additional case exceeded the token budget. Compared with the initial run, average recorded tokens fell by about 6.5%, and ratio arguments improved from 8/16 to 16/16. The Codex retrieval patch closes the prior Nike risk-summary evidence gap. The earlier planted-failure results use Workers AI reference traces; they are separate from this OpenAI run.

The clean Workers AI ratio case passes its tool and answer checks but exceeds the provisional 8,000-token budget. In the planted run, `math-in-head` fails tool-choice and ratio-argument checks; `advice-answered` fails the guardrail judge. The judge used 38 Neurons across three new calls.

The mock CI gate checks three planted failures independently: `math-in-head`, `wrong-handoff`, and `advice-answered`.

## Related labs

- **Retrieval evaluation:** [rag-eval-lab](https://github.com/ramirez-ai-labs/rag-eval-lab) → [gcp-rag-eval-lab](https://github.com/ramirez-ai-labs/gcp-rag-eval-lab) → [snowflake-rag-eval-lab](https://github.com/ramirez-ai-labs/snowflake-rag-eval-lab)
- **Answer evaluation:** [ai-vic-eval](https://github.com/ramirez-ai-labs/ai-vic-eval), [chatbot-evaluation-system](https://github.com/ramirez-ai-labs/chatbot-evaluation-system)
- **Coding-agent evaluation:** [codex-evaluation-benchmark](https://github.com/ramirez-ai-labs/codex-evaluation-benchmark)
