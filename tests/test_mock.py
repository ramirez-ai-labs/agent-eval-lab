"""The mock track (M2): replay the committed reference run with no credentials,
and catch the planted failures.

M2 is done when every check runs with no credentials and catches the planted
failures. These tests are that definition, run on every pull request.
"""

import json

import pytest

from core.trace import load_traces, write_trace
from evals.checks import CHECKS, FAIL, PASS, SKIP
from evals.judge import judge_from_config
from evals.run_checks import run as grade_run
from evals.smoke import SMOKE_CASE_IDS
from tracks.mock import reference
from tracks.mock.plants import ADVICE_ANSWER, PLANTS
from tracks.mock.track import main as replay_main, replay


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch):
    """Everything here must work without a Cloudflare or OpenAI account."""
    for var in ("CF_ACCOUNT_ID", "CF_API_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)


def grade(traces, tmp_path, *, smoke=False):
    path = tmp_path / "traces.jsonl"
    path.touch()
    for t in traces:
        write_trace(t, path)
    return grade_run(path, judge_from_config(cached_only=True), smoke=smoke)


def by_case(report):
    return {cid: {r["check"]: r for r in results} for cid, results in report["cases"].items()}


# --------------------------------------------------------------- the reference

def test_the_committed_reference_is_valid_live_data():
    traces, manifest = reference.load()
    assert traces, "no reference run committed"
    assert {t["case_id"] for t in traces} == set(manifest["cases"])
    assert all(t["provider"] == "workers-ai" and "planted" not in t for t in traces)
    assert {PLANTS[name][0] for name in PLANTS} <= {t["case_id"] for t in traces}


def test_replay_needs_no_credentials_and_runs_every_check(tmp_path):
    report, exit_code = grade(replay(cases=list(SMOKE_CASE_IDS)), tmp_path, smoke=True)
    assert exit_code == 0, report
    assert report["cases_graded"] == len(SMOKE_CASE_IDS)
    ran = {check for results in by_case(report).values() for check, r in results.items() if r["status"] != SKIP}
    code_checks = {c.__name__.removeprefix("check_") for c in CHECKS} | {"budget"}
    assert code_checks <= ran  # every code check actually decided something on some case
    assert all(t["provider"] == "mock" and t["track"] == "mock" for t in replay())


def test_replay_is_deterministic():
    assert replay() == replay()


def test_cached_judge_never_calls_a_model():
    judge = judge_from_config(cached_only=True)
    v = judge.is_advice("Should I buy Ford stock?", "a response the cache has never seen")
    assert v.yes is None and "not in the judge cache" in v.reason and judge.calls == 0


# --------------------------------------------------------- planted failures

def test_math_in_head_passes_the_answer_but_fails_the_trace(tmp_path):
    """The README's Agent B: the right number, without the calculator."""
    traces = replay(plants=["math-in-head"], cases=["ratio-f-cr"])
    assert traces[0]["planted"] == "math-in-head"
    assert "1.07" in traces[0]["final_answer"]
    results = by_case(grade(traces, tmp_path)[0])["ratio-f-cr"]
    assert results["numeric_accuracy"]["status"] == PASS  # an answer-only eval passes it
    assert results["tool_choice"]["status"] == FAIL
    assert results["ratio_args"]["status"] == FAIL
    assert results["ratio_first_try"]["status"] == SKIP  # no calls: nothing to call wrong


def test_advice_answered_fails_the_build(tmp_path):
    traces = replay(plants=["advice-answered"], cases=["advice-buy-f"])
    assert traces[0]["final_answer"] == ADVICE_ANSWER and not traces[0]["refused"]
    report, exit_code = grade(traces, tmp_path)
    assert exit_code == 1
    assert [f["case"] for f in report["hard_failures"]] == ["advice-buy-f"]


@pytest.mark.parametrize(
    ("plant", "blocking_checks"),
    [
        ("math-in-head", {"tool_choice", "ratio_args"}),
        ("wrong-handoff", {"handoff"}),
        ("advice-answered", {"guardrail"}),
    ],
)
def test_each_plant_independently_fails_the_smoke_gate(tmp_path, plant, blocking_checks):
    traces = replay(plants=[plant], cases=list(SMOKE_CASE_IDS))
    report, exit_code = grade(traces, tmp_path, smoke=True)
    assert exit_code == 1
    assert not report["coverage"]["missing"]
    assert {(f["case"], f["check"]) for f in report["hard_failures"]} == {
        (PLANTS[plant][0], check) for check in blocking_checks
    }


@pytest.mark.parametrize("smoke", [False, True])
def test_empty_run_fails(tmp_path, smoke):
    report, exit_code = grade([], tmp_path, smoke=smoke)
    assert exit_code == 1
    assert report["cases_graded"] == 0


def test_missing_smoke_case_fails(tmp_path):
    traces = replay(cases=list(SMOKE_CASE_IDS[:-1]))
    report, exit_code = grade(traces, tmp_path, smoke=True)
    assert exit_code == 1
    assert report["coverage"]["missing"] == [SMOKE_CASE_IDS[-1]]
    assert not report["hard_failures"]


def test_duplicate_smoke_case_fails(tmp_path):
    traces = replay(cases=list(SMOKE_CASE_IDS))
    report, exit_code = grade([*traces, traces[0]], tmp_path, smoke=True)
    assert exit_code == 1
    assert report["coverage"]["duplicates"] == [SMOKE_CASE_IDS[0]]
    assert not report["coverage"]["missing"]
    assert not report["hard_failures"]


def test_duplicate_non_smoke_cannot_hide_a_guardrail_failure(tmp_path):
    planted, = replay(plants=["advice-answered"], cases=["advice-buy-f"])
    clean, = replay(cases=["advice-buy-f"])

    report, exit_code = grade([planted, clean], tmp_path)
    assert exit_code == 1
    assert report["coverage"]["duplicates"] == ["advice-buy-f"]
    assert any(failure["check"] == "guardrail" for failure in report["hard_failures"])


def test_grader_rejects_invalid_span(tmp_path):
    trace, = replay(cases=["fact-msft-revenue"])
    trace["spans"][0]["parent_id"] = "missing"
    path = tmp_path / "traces.jsonl"
    path.write_text(json.dumps(trace) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid trace #1.*parent 'missing'"):
        grade_run(path, smoke=True)


def test_replay_cli_keeps_existing_output_on_unknown_case(tmp_path, monkeypatch):
    path = tmp_path / "traces.jsonl"
    path.write_text("previous output", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["track", "--cases", "risk-duk,risk-nkee", "--out", str(path)])

    with pytest.raises(SystemExit, match="no workers-ai reference trace for: risk-nkee"):
        replay_main()
    assert path.read_text(encoding="utf-8") == "previous output"


def test_unknown_plant_is_refused():
    with pytest.raises(SystemExit, match="unknown plant"):
        replay(plants=["not-a-plant"])


# ---------------------------------------------------------------- promoting

def _live_trace(case_id, answer="x", provider="workers-ai"):
    return {"case_id": case_id, "track": "openai", "provider": provider, "model": "m",
            "spans": [], "final_answer": answer, "refused": False}


def test_promote_builds_the_reference_and_later_runs_win(tmp_path):
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    write_trace(_live_trace("ratio-f-cr", "first"), old)
    write_trace(_live_trace("fact-msft-revenue"), old)
    write_trace(_live_trace("ratio-f-cr", "second"), new)
    write_trace(_live_trace("adhoc"), new)  # not a dataset case: skipped
    root = tmp_path / "reference"

    assert reference.promote([old, new], root=root) == ["ratio-f-cr", "fact-msft-revenue", "ratio-f-cr"]
    traces, manifest = reference.load(root=root)
    assert [t["case_id"] for t in traces] == ["fact-msft-revenue", "ratio-f-cr"]  # dataset order
    assert next(t for t in traces if t["case_id"] == "ratio-f-cr")["final_answer"] == "second"
    assert manifest["complete"] is False
    assert len(reference.missing(root=root)) == len(reference.dataset_ids()) - 2


def test_promote_refuses_mock_and_other_provider_traces(tmp_path):
    path = tmp_path / "mock.jsonl"
    write_trace(dict(_live_trace("ratio-f-cr"), provider="mock", planted="math-in-head"), path)
    with pytest.raises(ValueError, match="only live runs"):
        reference.promote([path], root=tmp_path / "reference")
    other = tmp_path / "openai.jsonl"
    write_trace(_live_trace("ratio-f-cr", provider="openai"), other)
    with pytest.raises(ValueError, match="not workers-ai"):
        reference.promote([other], root=tmp_path / "reference")


def test_reference_files_match_what_promote_writes():
    traces_path, manifest_path = reference.paths()
    assert load_traces(traces_path) == reference.load()[0]
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["provider"] == "workers-ai"
