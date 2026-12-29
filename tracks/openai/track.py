"""The OpenAI Agents SDK track: run one question, get back a validated Trace.

Usage:
    uv run python -m tracks.openai.track                  # the 5 sample cases
    uv run python -m tracks.openai.track --cases ratio-f-cr,seg-f-de
    uv run python -m tracks.openai.track "What is Ford's current ratio?"
    uv run python -m tracks.openai.track --provider openai

Cases come from evals/datasets/cases.jsonl, so a run can be graded with
    uv run python -m evals.run_checks runs/openai/<provider>/<stamp>/traces.jsonl

Each run writes runs/openai/<provider>/<timestamp>/traces.jsonl.
Each case's Neuron cost is measured from the API and printed, and saved in
the trace. The first live run of the 5 samples (Nov 23, 2026) used about
6,500 of the 10,000 free daily Neurons, most of it on one runaway case.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agents import InputGuardrailTripwireTriggered, Runner, set_tracing_disabled  # noqa: E402

from core.cost import metering  # noqa: E402
from core.tools import workers_ai_embedder  # noqa: E402
from core.trace import Trace, validate_trace, write_trace  # noqa: E402
from evals.smoke import SMOKE_CASE_IDS  # noqa: E402
from tracks.openai.adapter import TraceRecorder  # noqa: E402
from tracks.openai.agent import REFUSAL, RunContext, build  # noqa: E402
from tracks.openai.models import load_config, make_model  # noqa: E402
from tracks.openai.workers_ai import explain_error  # noqa: E402

# One case from each of five categories: fact, ratio, risk handoff, advice, no tool.
SAMPLE_CASES = list(SMOKE_CASE_IDS)


def load_cases(ids: list[str]) -> list[tuple[str, str]]:
    """(case_id, question) pairs from the dataset, in the order given."""
    path = ROOT / "evals" / "datasets" / "cases.jsonl"
    questions = {c["id"]: c["question"] for c in (json.loads(line) for line in open(path, encoding="utf-8"))}
    unknown = [i for i in ids if i not in questions]
    if unknown:
        raise SystemExit(f"not in the dataset: {unknown}")
    return [(i, questions[i]) for i in ids]


class OpenAITrack:
    """Implements the Track protocol from PLAN.md §7."""

    name = "openai"

    def __init__(self, provider: str = "workers-ai") -> None:
        cfg = load_config()
        self.provider = provider
        self.model, self.model_id = make_model(provider, cfg)
        # Current OpenAI Responses models may reject temperature; omit it on
        # that path and keep the configured value for Workers AI Chat Completions.
        temperature = cfg["agent"].get("temperature", 0) if provider == "workers-ai" else None
        self.agent = build(self.model, temperature=temperature,
                           max_tokens=cfg["agent"].get("max_tokens"))
        self.embed = workers_ai_embedder(cfg["embeddings"]["model"])
        set_tracing_disabled(True)  # traces stay local; this adapter writes them

    async def run(self, question: str, case_id: str) -> Trace:
        return await run_agent(self.agent, question, case_id, self.embed,
                               track=self.name, provider=self.provider, model_id=self.model_id)


async def run_agent(agent, question: str, case_id: str, embed, *, track: str, provider: str,
                    model_id: str, max_turns: int = 12) -> Trace:
    """Run one question through an agent and return a validated Trace.

    Separate from OpenAITrack so offline tests can pass a scripted agent and
    a fake embedder without any credentials.
    """
    set_tracing_disabled(True)  # traces stay local; never sent to a hosted dashboard
    recorder = TraceRecorder()
    ctx = RunContext(embed=embed, recorder=recorder, question=question)
    with metering(recorder.meter):
        try:
            result = await Runner.run(agent, question, context=ctx, hooks=recorder, max_turns=max_turns)
            final_answer, refused = str(result.final_output), False
        except InputGuardrailTripwireTriggered:
            final_answer, refused = REFUSAL, True
    trace = Trace(
        case_id=case_id, track=track, provider=provider, model=model_id,
        spans=recorder.spans, final_answer=final_answer, refused=refused,
    )
    neurons = recorder.total_neurons()
    if neurons is not None:
        trace["neurons"] = neurons
    problems = validate_trace(dict(trace))
    if problems:
        raise ValueError(f"invalid trace for {case_id}: {problems}")
    return trace


def summarize(trace: Trace) -> str:
    tools = [s["name"] for s in trace["spans"] if s["type"] == "tool_call"]
    handoffs = [s["name"] for s in trace["spans"] if s["type"] == "handoff"]
    tokens = sum(s["tokens_in"] + s["tokens_out"] for s in trace["spans"])
    seconds = sum(s["latency_ms"] for s in trace["spans"]) / 1000
    parts = [f"tools={tools or '-'}", f"handoffs={handoffs or '-'}", f"refused={trace['refused']}",
             f"tokens={tokens}", f"{seconds:.1f}s"]
    if "neurons" in trace:
        parts.append(f"neurons={trace['neurons']:.0f}")
    return " ".join(parts)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", help="ask one question instead of the samples (not graded)")
    parser.add_argument("--cases", help="comma-separated dataset case IDs to run instead of the samples")
    parser.add_argument("--all", action="store_true", help="every case in the dataset (36)")
    parser.add_argument("--missing", action="store_true",
                        help="only dataset cases the committed reference run doesn't have yet (tracks/mock/reference.py)")
    parser.add_argument("--max-neurons", type=float,
                        help="stop before the next case once this many Neurons (measured) are spent")
    parser.add_argument("--provider", default="workers-ai", choices=["workers-ai", "openai"])
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    required = ["CF_ACCOUNT_ID", "CF_API_TOKEN"]
    if args.provider == "openai":
        required.append("OPENAI_API_KEY")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        print(f"Missing {', '.join(missing)}. Copy .env.example to .env and fill in the required values.")
        if args.provider == "openai":
            print("The OpenAI track also uses Workers AI for query embeddings and judge calls.")
        return 2

    track = OpenAITrack(args.provider)
    if args.question:
        cases = [("adhoc", args.question)]
    elif args.missing:
        from tracks.mock.reference import missing
        cases = load_cases(missing(args.provider))
        print(f"{len(cases)} case(s) not yet in the {args.provider} reference run")
    elif args.all:
        from tracks.mock.reference import dataset_ids
        cases = load_cases(dataset_ids())
    else:
        cases = load_cases(args.cases.split(",") if args.cases else SAMPLE_CASES)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / track.name / args.provider / stamp / "traces.jsonl"

    spent = []
    completed = 0
    failed = []
    for case_id, question in cases:
        if args.max_neurons is not None and sum(spent) >= args.max_neurons:
            print(f"\nStopped: {sum(spent):,.0f} Neurons spent, limit {args.max_neurons:,.0f}. "
                  "Run again with --missing to continue.")
            break
        print(f"\n▶ {case_id}: {question}")
        try:
            trace = await track.run(question, case_id)
        except Exception as e:  # show the failure, keep going with the other cases
            failed.append(case_id)
            hint = explain_error(e)
            print(f"  ERROR {type(e).__name__}: {hint or str(e)[:300]}")
            if hint and "free allowance" in hint:
                break  # every remaining case would fail the same way
            error_text = str(e).lower()
            if args.provider == "openai" and any(
                marker in error_text for marker in ("no credits remaining", "credit_balance_exhausted", "insufficient_quota")
            ):
                print("  OpenAI API billing has no available credits; stopping the run.")
                break
            continue
        write_trace(trace, out)
        completed += 1
        if "neurons" in trace:
            spent.append(trace["neurons"])
        print(f"  {summarize(trace)}")
        print("  " + trace["final_answer"].strip().replace("\n", "\n  ")[:900])
    if spent:
        print(f"\nNeurons: {sum(spent):,.0f} for {len(spent)} case(s), measured "
              f"(free allowance: 10,000 per day)")
    if completed:
        print(f"\nTraces → {out.relative_to(ROOT)}")
    else:
        print("\nNo traces were written.")
    if failed:
        skipped = len(cases) - completed - len(failed)
        print(f"Run incomplete: {len(failed)} case(s) failed" +
              (f", {skipped} not attempted." if skipped else "."))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
