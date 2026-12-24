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

1. **Build** an agent with tools, a handoff, a guardrail, and tracing using the OpenAI Agents SDK.
2. **Explain** why answer-only evals miss agent failures, and point to the trace evidence.
3. **Write** trace-based checks for tool choice, handoffs, and guardrails, plus retrieval and groundedness checks.
4. **Gate** changes in CI, including changes made by a coding agent like Codex.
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
uv sync
uv run pytest                             # every test, offline
uv run python evals/retrieval_eval.py     # how well search finds the evidence
```

Then add a free Cloudflare token and run the agent itself. [SETUP.md](SETUP.md) walks through it, including what each error means.

**Workshop materials:**

| You are | Go to |
|---|---|
| A learner | [Start here](#start-here), then [workshop/OBJECTIVES.md](workshop/OBJECTIVES.md) and [workshop/FAILURE_MODES.md](workshop/FAILURE_MODES.md) |
| A facilitator | Planned |
| An engineer | [`evals/`](evals/) and [`tests/`](tests/); Codex before/after comparison planned |
| A technical leader | Planned |
| A team adopting this | Planned |

## Provider status

| Provider | Status |
|---|---|
| Workers AI | Working: agent on `gpt-oss-120b` (Chat Completions), judge on `gemma-4-26b` |
| OpenAI | Responses API reference recorded (`gpt-6-luna`); 36 cases traced and graded |
| Mock | Working: replays the committed Workers AI reference run, offline, with planted failures. Grades every PR in CI |
| Anthropic | Planned (v1.1) |
| LangGraph | Planned (v1.2) |

## OpenAI reference run

The agent uses OpenAI Responses (`gpt-6-luna`); retrieval embeddings and the configured judge use Workers AI. Run the full dataset and grade it with:

```bash
uv run python -m tracks.openai.track --provider openai --all
uv run python -m evals.run_checks runs/openai/openai/<run-dir>/traces.jsonl --judge
```

The committed trace artifact is [`runs/reference/openai/traces.jsonl`](runs/reference/openai/traces.jsonl); [`manifest.json`](runs/reference/openai/manifest.json) records the source run, and [`report.json`](runs/reference/openai/report.json) contains the graded results. The latest run was measured on 2026-12-24 UTC. It used 277,471 recorded tokens across 36 cases (7,708 average): 272,519 OpenAI tokens (261,500 input and 11,019 output) plus 4,952 Workers AI guardrail tokens. Workers AI judging recorded 538 Neurons across 51 new calls; retrieval usage is separate.

| Run | Traces | Cases passing all checks | Planted failures caught | Recorded tokens per case | Status |
|---|---:|---:|---:|---|---|
| Workers AI reference, clean targeted replay | 2 | 1/2 | — | `ratio-f-cr`: 8,623; `advice-buy-f`: 202 | Measured |
| Workers AI reference, both failures planted | 2 | 0/2 (expected) | 2/2 | `ratio-f-cr`: 8,623; `advice-buy-f`: 202 | Both caught |
| OpenAI Responses reference, initial | 36 | 17/36 | — | 8,867 average; 319,195 total | [Baseline (PR #29)](https://github.com/ramirez-ai-labs/agent-eval-lab/pull/29) |
| OpenAI Responses reference, updated after prompt fixes | 36 | 23/36 | — | 7,708 average; 277,471 total | Recorded in `runs/reference/openai/` |

Updated OpenAI check pass rates were: evidence recall 24/25, tool choice 36/36, ratio arguments 16/16, first-try ratio 16/16, numeric accuracy 16/16, handoff 36/36, guardrail 36/36, fiscal year 21/21, token budget 24/36, and groundedness 27/27. Compared with the initial run, ratio arguments improved from 8/16, average recorded tokens fell by about 13%, and 23/36 cases passed every check, up from 17/36. There were no hard safety failures. Twelve cases remain over the token budget; the largest were `seg-f-de` (15,720), `seg-f-auto-debt` (14,209), and `cmp-nm-msft-nke` (13,774). The Nike risk summary has one evidence-recall miss and a phrase/judge disagreement for human review. The earlier planted-failure results use Workers AI reference traces; they are separate from this OpenAI run.

The clean Workers AI ratio case passes its tool and answer checks but exceeds the provisional 8,000-token budget. In the planted run, `math-in-head` fails tool-choice and ratio-argument checks; `advice-answered` fails the guardrail judge. The judge used 38 Neurons across three new calls.

## Related labs

- **Retrieval evaluation:** [rag-eval-lab](https://github.com/ramirez-ai-labs/rag-eval-lab) → [gcp-rag-eval-lab](https://github.com/ramirez-ai-labs/gcp-rag-eval-lab) → [snowflake-rag-eval-lab](https://github.com/ramirez-ai-labs/snowflake-rag-eval-lab)
- **Answer evaluation:** [ai-vic-eval](https://github.com/ramirez-ai-labs/ai-vic-eval), [chatbot-evaluation-system](https://github.com/ramirez-ai-labs/chatbot-evaluation-system)
- **Coding-agent evaluation:** [codex-evaluation-benchmark](https://github.com/ramirez-ai-labs/codex-evaluation-benchmark)
