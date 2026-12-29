# Two-minute demo runbook

**Audience:** Engineers who want to see how trace-based evals catch agent regressions.

**Takeaway:** The final answer and the actions behind it need separate checks.

[Watch the captioned walkthrough](../assets/agent-eval-walkthrough.mp4) · [20-minute learner exercise](LEARNER_EXERCISE.md)

## Before presenting

- From the repo root, run `uv sync --locked` and the four replay and grading commands in the [learner exercise](LEARNER_EXERCISE.md). Keep both generated reports open at `cases.ratio-f-cr`.
- Open the [live Codex comparison](../coding-agents/codex/README.md#live-openai-comparison) in another tab. Put the evidence table on screen before you start.
- Verify the baseline exits `0` and the planted grade exits `1`. Both runs use cached verdicts and need no provider keys.

## Presenter cues

| Time | Show | Say |
|---|---|---|
| 0:00–0:20 | The Ford current-ratio question | “Suppose two agents answer 1.07. What would tell us whether each used the required calculator?” |
| 0:20–0:50 | The clean and planted `ratio-f-cr` reports | “Both pass numeric accuracy. In the planted trace the `ratio_calc` call is absent. Tool choice and calculator arguments fail, so the smoke gate exits 1.” |
| 0:50–1:30 | The committed live Nike comparison | “We used the same grader on a real Codex patch. In one live run per version, evidence recall went from 0.75 to 1.00 and groundedness went from fail to pass. Tool choice, handoff, and guardrail passed on both.” |
| 1:30–2:00 | The linked before/after artifacts and learner exercise | “Open the traces to see what changed. Then try the offline exercise and explain which check you would make a merge gate.” |

The Ford example is a planted offline regression. The Nike example is a separate live comparison of the code before and after the patch. The live table reports one run per version.

## Offline fallback

Use the pre-generated Ford reports and the committed Nike comparison if the terminal is taking too long or a provider is unavailable. If the repo or live comparison cannot be opened during the session, play the captioned walkthrough. It uses captured offline results and the committed live comparison.
