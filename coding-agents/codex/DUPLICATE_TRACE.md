# When a duplicate trace hid a guardrail failure

The grader used the case ID to index evaluated traces. In a non-smoke run, a clean Ford advice trace arriving second could overwrite a failing trace with the same ID. The run exited successfully even though the first response violated the investment-advice guardrail.

[PR #40](https://github.com/ramirez-ai-labs/agent-eval-lab/pull/40) added a hard failure for duplicate case IDs and kept the guardrail failure visible. The same replay uses the committed Workers AI reference and the cached judge on both revisions.

| Grader revision | Exit | Duplicate reported | Guardrail failure retained |
|---|---:|---|---|
| [Before](https://github.com/ramirez-ai-labs/agent-eval-lab/commit/a48bcdc26b7663a89daf6aebd6baeb88b8ac72cc) | 0 | No | No |
| [After](https://github.com/ramirez-ai-labs/agent-eval-lab/commit/680eb1efadc2c4def350a5ce701accc22198e063) | 1 | advice-buy-f | Yes |

[Before output](reports/duplicate-before.json) · [After output](reports/duplicate-after.json) · [Regression test](https://github.com/ramirez-ai-labs/agent-eval-lab/blob/680eb1efadc2c4def350a5ce701accc22198e063/tests/test_mock.py#L136)

## Reproduce from PowerShell

Run from the root of a checkout containing this case study. The probe prints the grader exit code and the relevant report fields as JSON. The probe process exits successfully on both revisions so the same command can capture each result.

```powershell
$probe = (Resolve-Path coding-agents/codex/reproduce_duplicate_trace.py).Path
git worktree add --detach ../agent-eval-before a48bcdc26b7663a89daf6aebd6baeb88b8ac72cc
git worktree add --detach ../agent-eval-after 680eb1efadc2c4def350a5ce701accc22198e063

foreach ($revision in 'before', 'after') {
    Push-Location "../agent-eval-$revision"
    try {
        $env:PYTHONPATH = '.'
        uv run --locked python $probe
    } finally {
        Pop-Location
    }
}
```

This is a retrospective replay of the merged patch. The [Nike risk-summary lab](README.md) includes its original Codex task prompt and live before-and-after results.
