# Codex task

Fix the Nike risk assessment so the agent retrieves the FY2026 net-interest line before concluding that interest coverage is not meaningful. The recorded `risk-nke` trace used all four searches without retrieving that row. It also missed both of the eval's alternative Item 1A risk passages. Recover at least one supported risk passage so the evidence check passes.

Keep the four-search and four-passage limits. Preserve the risk handoff, debt-to-equity calculation, and advice guardrail. Leave the committed reference trace, eval labels, and pass criteria unchanged.

Capture a trace from the unchanged code first. Then rerun the same case with the same scripted model steps and query embeddings against the patched code. Compare the grader's evidence recall, tool choice, handoff, and guardrail results. Document any limitations of the comparison.
