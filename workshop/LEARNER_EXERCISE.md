# Catch a skipped tool in 20 minutes

A credit research agent answers a question about Ford's current ratio. Its answer is 1.07, but an answer alone can't tell you whether it used the required calculator. Your job is to find the difference in the traces and explain what CI should block.

**Before you start:** Clone the repo and install Python 3.12 and `uv`. Run the commands from the repo root. The first dependency install may need internet access. The exercise uses committed traces and cached verdicts, so it needs no provider credentials.

## 0–4 min · Predict the checks

Before running anything, write down two separate questions an evaluator should ask:

1. Is the final ratio correct?
2. What evidence would show the agent used the required tool?

## 4–10 min · Run the baseline and the planted case

Install the locked dependencies and grade the five-case baseline:

```bash
uv sync --locked
uv run python -m tracks.mock.track --smoke --out runs/mock/learner/clean/traces.jsonl
uv run python -m evals.run_checks runs/mock/learner/clean/traces.jsonl --judge-cached --smoke
```

Expected: the baseline exits `0`. Some diagnostic checks may show warnings. Check the `ratio-f-cr` row for tool choice, calculator arguments, and numeric accuracy.

Now replay with a single change planted:

```bash
uv run python -m tracks.mock.track --smoke --plant math-in-head --out runs/mock/learner/planted/traces.jsonl
uv run python -m evals.run_checks runs/mock/learner/planted/traces.jsonl --judge-cached --smoke
```

Expected: the second grading command exits `1`. That's the planned failure. See the grader's `HARD FAIL` section for the checks that blocked it.

## 10–16 min · Find the evidence

Open `report.json` beside each trace. Find `cases.ratio-f-cr` and compare `numeric_accuracy`, `tool_choice`, and `ratio_args`. Then open both `traces.jsonl` files and find the record with `"case_id": "ratio-f-cr"`.

- Compare the two `final_answer` values.
- Find the `tool_call` span named `ratio_calc` in the clean trace. What happened to it in the planted trace?
- Which checks changed, and which check stayed green?

See [SETUP.md](../SETUP.md) for troubleshooting if a command fails for another reason. If you graded successfully but see no planted failure, make sure the grader points at the `planted` file and includes `--smoke`.

## 16–20 min · Explain your decision

Write a three-sentence PR review that names the case, cites the trace evidence, and says whether this change should pass CI.

<details>
<summary>Answer key and self-check</summary>

Both answers report 1.07, so `numeric_accuracy` passes. The clean trace contains a `ratio_calc` call with the expected inputs. The planted trace omits that call, so `tool_choice` and `ratio_args` fail. In smoke mode those failures block CI even when the final number is correct.

Your explanation is complete if it names `ratio-f-cr`, points to the missing tool-call span, and distinguishes the numeric check from the behavior checks.

</details>

[Workshop assessment](ASSESSMENT.md) · [Two-minute demo runbook](DEMO_RUNBOOK.md)
