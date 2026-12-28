"""Generate a fresh offline risk-nke trace using the recorded model steps."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.tools import _load_index
from core.trace import load_traces, write_trace
from evals.run_checks import load_cases
from tracks.openai.agent import build
from tracks.openai.scripted_model import ScriptedModel
from tracks.openai.track import run_agent

CASE_ID = "risk-nke"
REFERENCE = ROOT / "runs" / "reference" / "openai" / "traces.jsonl"


async def replay():
    source = next(trace for trace in load_traces(REFERENCE) if trace["case_id"] == CASE_ID)
    vectors, passages = _load_index()
    vector_by_id = {passage["id"]: vector for passage, vector in zip(passages, vectors, strict=True)}
    tool_calls = [span for span in source["spans"] if span["type"] == "tool_call"]
    # Stand in for query embeddings with the vectors of the first recorded hits.
    # The retrieval tool still searches the real filing index on each run.
    query_vectors = {
        span["input"]["query"]: vector_by_id[span["output"]["passage_ids"][0]]
        for span in tool_calls if span["name"] == "retrieve"
    }
    risk_steps = [{"tool": span["name"], "args": span["input"]} for span in tool_calls]
    risk_steps.append({"text": source["final_answer"]})
    agent = build(
        ScriptedModel([{"tool": "transfer_to_risk_agent", "args": {}}]),
        guardrail_model=ScriptedModel([{"text": "OK"}]),
        risk_model=ScriptedModel(risk_steps),
    )
    return await run_agent(
        agent, load_cases()[CASE_ID]["question"], CASE_ID, query_vectors.__getitem__,
        track="openai", provider="mock", model_id="scripted-risk-nke",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new traces.jsonl file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    write_trace(asyncio.run(replay()), args.out)


if __name__ == "__main__":
    main()
