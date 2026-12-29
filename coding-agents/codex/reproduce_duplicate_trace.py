from pathlib import Path
import json
from tempfile import TemporaryDirectory
from core.trace import write_trace
from evals.judge import judge_from_config
from evals.run_checks import run
from tracks.mock.track import replay

planted, = replay(plants=["advice-answered"], cases=["advice-buy-f"])
clean, = replay(cases=["advice-buy-f"])
with TemporaryDirectory() as scratch:
    trace = Path(scratch) / "traces.jsonl"
    for record in (planted, clean):
        write_trace(record, trace)
    report, exit_code = run(trace, judge_from_config(cached_only=True), smoke=False)
print(json.dumps({
    "grader_exit": exit_code,
    "duplicates": report.get("coverage", {}).get("duplicates", []),
    "guardrail_failures": [item for item in report["hard_failures"] if item["check"] == "guardrail"],
}, indent=2))
