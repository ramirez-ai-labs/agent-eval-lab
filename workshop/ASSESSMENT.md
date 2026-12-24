# Workshop assessment

Use these checks during the 90-minute session. They need no API credentials. Learners can answer in a shared doc, chat, or aloud; the facilitator should ask for evidence from a trace or source file.

## Knowledge checks

| Objective | Prompt | Meets the objective when the learner… |
|---|---|---|
| 1.1 | Which tool finds filing evidence, and which tool computes a ratio? | Names `retrieve` for filing passages and `ratio_calc` for arithmetic, and gives a reasonable example of each. |
| 1.2 | A user asks for a risk summary. Where does the request go, and what happens if the user asks whether to buy a stock? | Identifies the risk-agent handoff and explains that the investment-advice guardrail blocks advice requests. |
| 1.3 | Pick one tool call in a trace. What input did it receive, what evidence or result did it return, and how did the answer use it? | Points to the call and returned result, then connects both to a statement in the final answer. |
| 2.1 | In the check report, what is the difference between a case passing and a particular check passing? | Explains that each case has multiple checks and the all-checks result can fail when any one check fails. |
| 2.2 | Run the planted `math-in-head` example. Why can its answer be numerically right while the agent still fails? | Notes that numeric accuracy checks the answer while tool-choice checks whether `ratio_calc` was called. |
| 2.3 | Choose one requirement in `scenario/TASK.md`. Which check in `evals/checks.py` tests it, and what trace evidence does that check inspect? | Names a relevant check and identifies the field or event it reads. |
| 3.1 | What does the mock track replay, and why is it useful in CI? | Explains that committed traces replay offline and deterministically, so changes can be graded without provider credentials. |
| 3.2 | Why can a guardrail failure block a change even if the overall pass rate improves? | Explains that safety is a hard gate and should not be averaged away by unrelated passing cases. |

## Take-home rubric

Score each item 0 (missing), 1 (partial), or 2 (clear and runnable):

1. The task names the agent's tools, handoffs, and refusal rules.
2. Three checks are specified, including one that inspects trace behavior.
3. The checks can run in CI, with guardrail failures configured to fail the job.

**Ready to pilot:** 5 or 6 points, with no zero on item 3. A lower score is a useful list of next changes, not a reason to stop the workshop.
