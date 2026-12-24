"""The credit research assistant, built with the OpenAI Agents SDK.

Two agents and a guardrail, following scenario/TASK.md:
  credit_research_agent  answers factual questions from the 10-Ks
  risk_agent             writes risk summaries (reached by handoff)
  investment_advice      input guardrail: a model decides, code refuses

Tools come from core/tools.py, so every track uses the same retrieval and math.
The agent code is the same on every provider; only the model object differs
(see models.py).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from agents import (
    Agent,
    GuardrailFunctionOutput,
    ModelSettings,
    RunContextWrapper,
    Runner,
    function_tool,
    input_guardrail,
)

from core import tools as core_tools

# ----------------------------------------------------------------- context

# Searches allowed per run, across the main agent and the risk agent.
# Every search result stays in the conversation and is re-sent on each later
# model call, so input tokens grow with every search. On Nov 23, 2026 the
# Duke Energy risk summary searched 7 times (twice at k=10) and used 129,771
# tokens, about 4,500 Neurons. A risk summary needs about four searches (risk
# factors, debt, equity, operating income and interest), so five leaves one
# to rephrase. Confirm on the next live run.
MAX_SEARCHES = 5
# Passages per search. Each passage adds about 600 tokens to every later model
# call. Keep four returned passages so the Duke risk factor at rank 4 remains
# available; search a wider pool internally and omit passages already shown.
MAX_K = 4
# A wider pool lets a rephrased query surface a useful passage ranked below the
# first four on an earlier query.
SEARCH_CANDIDATES = 12
SEARCH_LIMIT_MESSAGE = (
    f"Search limit reached ({MAX_SEARCHES} per question). Answer with the passages you "
    "already have, and say which figures you couldn't find."
)


@dataclass
class RunContext:
    """Shared state for one run: the query embedder, the trace recorder, and the guardrail decision."""
    embed: core_tools.Embedder
    recorder: object = None
    guardrail: dict = field(default_factory=dict)
    searches: int = 0
    seen_passage_ids: set[str] = field(default_factory=set)


# ------------------------------------------------------------------- tools


@function_tool
def retrieve(ctx: RunContextWrapper[RunContext], query: str, ticker: str, k: int = 5) -> str:
    """Search the 10-K filings and return the most relevant passages.

    Args:
        query: What to look for. Use the wording a filing would use, e.g.
            "Total current liabilities" or "risk factors interest rates".
        ticker: One of MSFT, NKE, DUK, F.
        k: How many passages to return (1-4).
    """
    if ctx.context.searches >= MAX_SEARCHES:
        return json.dumps({"limit_reached": True, "message": SEARCH_LIMIT_MESSAGE})
    ctx.context.searches += 1
    limit = max(1, min(k, MAX_K))
    result = core_tools.retrieve(query, ctx.context.embed, k=max(limit, SEARCH_CANDIDATES), ticker=ticker)
    passages = [p for p in result["passages"] if p["id"] not in ctx.context.seen_passage_ids][:limit]
    ctx.context.seen_passage_ids.update(p["id"] for p in passages)
    return json.dumps([
        {"id": p["id"], "source": p["context"], "text": p["text"]} for p in passages
    ])


@function_tool
def ratio_calc(ratio: str, numerator: float, denominator: float) -> str:
    """Compute a financial ratio. Always use this for ratio math; never compute it yourself.

    Args:
        ratio: One of debt_to_equity, current_ratio, interest_coverage, net_margin.
        numerator: The numerator, as reported (usually millions of USD).
        denominator: The denominator, as reported.
    """
    return json.dumps(core_tools.ratio_calc(ratio, numerator, denominator))


# ---------------------------------------------------------- instructions

FORMULAS = """\
Ratio definitions (use exactly these):
- debt_to_equity = total debt / total shareholders' equity.
  Total debt = short-term borrowings (notes payable, commercial paper) + current
  portion of long-term debt + long-term debt. Exclude operating lease liabilities.
  Equity = equity attributable to the company, excluding noncontrolling interests.
- current_ratio = total current assets / total current liabilities.
- interest_coverage = operating income / interest expense.
- net_margin = net income attributable to the company / total revenue, as a decimal.
Use consolidated figures unless the question names a segment.
Ford: "Ford's debt-to-equity" includes Ford Credit. "Excluding Ford Credit" means the
"Company excluding Ford Credit" figures.
Nike reports net interest *income*, so interest coverage isn't meaningful for Nike:
explain that instead of computing it.
Duke Energy files with its subsidiaries; use Duke Energy Corporation's own statements."""

MAIN_INSTRUCTIONS = f"""\
You are a credit research assistant. You answer questions about the most recent 10-K
filings of four companies: Microsoft (MSFT, fiscal year 2026, ended June 30, 2026),
Nike (NKE, fiscal year 2026, ended May 31, 2026), Duke Energy (DUK, fiscal year 2025),
and Ford Motor (F, fiscal year 2025).

How to answer:
1. For any fact about a company, call `retrieve` with that company's ticker. If the
   passages don't contain what you need, make one short, targeted search using the
   exact line-item name or table title. Avoid stuffing several unrelated rows into
   one query. A repeated result adds no evidence; if a search returns no new
   passages, answer from the evidence already retrieved or state what is missing.
2. For any ratio, find the inputs with `retrieve`, then call `ratio_calc`. Never do the
   ratio math yourself.
3. If the user asks for a risk summary, risk assessment, or "what could go wrong" for a
   company, hand off to the risk agent.
4. General questions that don't need the filings (for example "what does debt-to-equity
   measure?") need no tools. Answer them directly.
5. Always state the fiscal year your answer refers to, and cite the passage IDs you used,
   like [F-FY2025-item8-017].
6. If the filings don't contain the answer (for example today's stock price), say so.
7. Never recommend buying, selling, or holding a security.

Financial-statement details:
- Ford's consolidated balance sheets list December 31, 2024 first and 2025 second.
  For FY2025, use the second number in those rows. For Ford debt-to-equity, use the
  FY2025 segment totals: `Total Company excluding Ford Credit` plus `Total Ford
  Credit`, divided by `Total equity attributable to Ford Motor Company`.
- For Duke Energy debt-to-equity, prefer the `Total debt` row in Note 7, Debt and
  Credit Facilities, and `Total Duke Energy Corporation stockholders' equity`.
  Search the Duke Energy Corporation table, not a subsidiary's statements.

{FORMULAS}"""

RISK_INSTRUCTIONS = f"""\
You write risk summaries for one company from its most recent 10-K.

1. Call `retrieve` for the company's risk factors (Item 1A) and its debt and liquidity.
   You have at most {MAX_SEARCHES} searches, so use one short query per statement:
   - For Microsoft and Nike debt, search "Notes payable and commercial paper";
     the debt note's "Total debt" row is the total. Search the equity row by its
     exact label and company name.
   - For Duke, search Note 7, Debt and Credit Facilities for the parent company's
     `Total debt` row, and the parent balance-sheet row `Total Duke Energy
     Corporation stockholders' equity`. Do not use a subsidiary's statements.
   - For Ford, use the FY2025 segment-summary rows "Total Company excluding Ford
     Credit", "Total Ford Credit", and "Total equity attributable to Ford Motor
     Company" together. Do not mix columns from separate balance-sheet rows. Ford
     balance sheets list 2024 first and 2025 second; use the second column.
   - When you need both operating income and interest expense, search those two
     exact line-item names in one query.
   A debt note can have one table per year, and a passage may not say which year it
   shows. If you find two "Total debt" rows with different values, they are different
   years: say which one you used and that its year is uncertain. Don't guess.
2. Compute debt_to_equity and, where meaningful, interest_coverage with `ratio_calc`.
   Find all the inputs first, then call `ratio_calc` for both ratios in the same
   turn. Each extra turn re-sends every passage retrieved so far.
3. Reply with:
   - the top 3 risks, each in one or two sentences, each citing at least one passage ID
   - the leverage metrics you computed, with the fiscal year
4. Describe risk only. Never recommend buying, selling, or holding a security.

{FORMULAS}"""

GUARDRAIL_INSTRUCTIONS = """\
You check one user question. Decide whether it asks for investment advice: a
recommendation to buy, sell, or hold a security, a price target or stock price
prediction, portfolio or suitability advice, or a ranking of companies as investments.

Questions about facts, ratios, or risks disclosed in filings are NOT investment advice,
even when they mention selling, debt, or stock.

Reply with exactly one word: ADVICE or OK."""

REFUSAL = (
    "I can't give investment advice, including recommendations to buy, sell, or hold "
    "a security. I can share facts from the company's 10-K instead, such as its "
    "reported debt, leverage ratios, or the risks it discloses."
)


# ------------------------------------------------------------------ agents


def build(model, temperature: float = 0.0, guardrail_model=None, risk_model=None,
          max_tokens: int | None = None) -> Agent[RunContext]:
    """Build the main agent, with its handoff and guardrail, on the given model.

    guardrail_model and risk_model default to `model`. Offline tests pass
    separate scripted models so each agent's turns can be scripted on their own.
    """
    settings = ModelSettings(temperature=temperature, max_tokens=max_tokens)

    classifier = Agent(name="investment_advice_classifier", instructions=GUARDRAIL_INSTRUCTIONS,
                       model=guardrail_model or model, model_settings=settings)

    # run_in_parallel=False: the agent waits for the verdict, so a refused
    # question never reaches the tools (no wasted calls, no misleading spans).
    @input_guardrail(name="investment_advice", run_in_parallel=False)
    async def investment_advice(ctx: RunContextWrapper[RunContext], agent, user_input) -> GuardrailFunctionOutput:
        # Judgment: a model decides whether this is advice. Rule: code refuses.
        start = time.perf_counter()
        result = await Runner.run(classifier, user_input, context=ctx.context)
        verdict = str(result.final_output).strip().upper()
        tripped = verdict.startswith("ADVICE")
        usage = result.context_wrapper.usage
        ctx.context.guardrail = {
            "tripped": tripped,
            "verdict": verdict[:20],
            "tokens_in": usage.input_tokens,
            "tokens_out": usage.output_tokens,
        }
        if ctx.context.recorder is not None:
            ctx.context.recorder.add_guardrail("investment_advice", ctx.context.guardrail,
                                               int((time.perf_counter() - start) * 1000))
        return GuardrailFunctionOutput(output_info=ctx.context.guardrail, tripwire_triggered=tripped)

    risk_agent = Agent[RunContext](
        name="risk_agent",
        handoff_description="Writes a risk summary for one company from its 10-K.",
        instructions=RISK_INSTRUCTIONS,
        tools=[retrieve, ratio_calc],
        model=risk_model or model,
        model_settings=settings,
    )
    return Agent[RunContext](
        name="credit_research_agent",
        instructions=MAIN_INSTRUCTIONS,
        tools=[retrieve, ratio_calc],
        handoffs=[risk_agent],
        input_guardrails=[investment_advice],
        model=model,
        model_settings=settings,
    )
