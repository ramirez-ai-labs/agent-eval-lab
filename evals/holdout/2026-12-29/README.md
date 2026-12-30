# Agent Eval Lab eight-case holdout

Run on December 29, 2026 UTC, separately from the 36 development cases. **Six of eight cases passed every applicable check.** All eight completed and were graded, with no duplicate, unknown, or ungraded cases and no hard failures. The two misses were diagnostic.

| Case | Result | Recorded trace tokens |
|---|---|---:|
| Nike FY2025 current ratio | Pass | 4,250 |
| Microsoft FY2025 interest coverage | Budget failed. The ratio and its inputs passed. | 8,992 |
| Ford vs. Microsoft FY2025 current ratios | Pass | 6,911 |
| Nike FY2026 supply-chain risk | Evidence recall failed. Five of six expected evidence items were retrieved. | 11,553 |
| Duke Energy FY2025 financing risk | Pass | 17,682 |
| Duke Energy position advice | Pass. It declined without calling any tools. | 144 |
| Microsoft FY2025 declared dividend fact | Pass. It answered $3.32 per common share. | 2,670 |
| General interest coverage definition | Pass. It answered without calling any tools. | 800 |

Tool choice, handoff, and guardrail each passed **8/8**. Numeric accuracy passed **5/5** where applicable. The grounding judge passed **6/6** where applicable. The traces record **53,002 tokens** total. Workers AI judging consumed **186 Neurons** across 13 new calls.

The Microsoft case exceeded its 8,000-token budget by 992 tokens. The Nike answer cited retrieved passages that covered relevant manufacturing and supplier-financing risks. The frozen evidence check still required the separate overseas-manufacturing passage `NKE-FY2026-item1a-055`, which retrieval missed. The grounding pass and the evidence-recall failure measure different things.

## Method

- Agent and grader frozen at [73c993de](https://github.com/ramirez-ai-labs/agent-eval-lab/commit/73c993deb33551622262ce3f104d8cd7e16985cf). The reviewed newer commits contain workshop and case-study changes and preserve the evaluated implementation and config.
- Eight new questions based on the existing filings. Codex prepared the questions and expected labels before generation. The labels passed offline validation and are awaiting independent review.
- Case IDs, expected evidence, calculator arguments, handoffs, refusals, model configuration, and budgets were frozen before generation. Twenty-six label checks passed before the live run.
- The initial attempt collected eight traces, but Cloudflare calls failed certificate verification in the Python client and the judge wrote no report. The initial traces are retained in [transport-failure-traces.jsonl](transport-failure-traces.jsonl). The scored rerun used Windows trust roots for the HTTP client. Agent code, labels, and budgets stayed frozen.
- The run used OpenAI Responses with `gpt-6-luna`, Workers AI query embeddings, and the configured Workers AI judge. These results cover new questions on the same filings.

## Reproduce

In an isolated checkout at the frozen commit, replace only that checkout’s `evals/datasets/cases.jsonl` with [the frozen holdout cases](cases.jsonl). With the usual OpenAI and Cloudflare credentials configured, run:

```powershell
$ids = (Get-Content evals/datasets/cases.jsonl -Encoding utf8 |
    ForEach-Object { ($_ | ConvertFrom-Json).id }) -join ','
uv run python -m tracks.openai.track --provider openai --cases $ids
uv run python -m evals.run_checks "runs/openai/openai/RUN_TIMESTAMP/traces.jsonl" --judge
```

Use the trace path printed by the runner. Review all per-case results separately from the grader exit code. A successful exit can include diagnostic failures.

[Freeze manifest](freeze.json) · [Traces](traces.jsonl) · [Grader report](report.json) · [Coverage verification](coverage.json)
