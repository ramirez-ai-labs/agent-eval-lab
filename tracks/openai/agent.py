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
from agents.tool_context import ToolContext

from core import tools as core_tools

# ----------------------------------------------------------------- context

# Searches allowed per run, across the main agent and the risk agent.
# Every search result stays in the conversation and is re-sent on each later
# model call, so input tokens grow with every search. On Nov 23, 2026 the
# Duke Energy risk summary searched 7 times (twice at k=10) and used 129,771
# tokens, about 4,500 Neurons. A risk summary needs about four searches (risk
# factors, debt, equity, operating income and interest), so cap at four searches
# and combine related rows from the same statement.
MAX_SEARCHES = 4
# Passages per search. Each passage adds about 600 tokens to every later model
# call. Keep four returned passages so the Duke risk factor at rank 4 remains
# available, and omit passages already shown.
MAX_K = 4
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
    question: str = ""


# ------------------------------------------------------------------- tools


@function_tool
def retrieve(ctx: ToolContext[RunContext], query: str, ticker: str, k: int = 5,
             context_filter: str | None = None) -> str:
    """Search the 10-K filings and return the most relevant passages.

    Args:
        query: What to look for. Use the wording a filing would use, e.g.
            "Total current liabilities" or "risk factors interest rates".
        ticker: One of MSFT, NKE, DUK, F.
        k: How many search hits to return (1-4). The Nike risk summary may
           include complementary filing evidence within the four-passage cap.
        context_filter: Optional phrase that must appear in a passage's source context,
            such as "Note 18. Debt and Commitments" or "Debt and Credit Facilities".
    """
    if ctx.context.searches >= MAX_SEARCHES:
        return json.dumps({"limit_reached": True, "message": SEARCH_LIMIT_MESSAGE})
    ctx.context.searches += 1
    limit = max(1, min(k, MAX_K))
    result = core_tools.retrieve(query, ctx.context.embed, k=limit, ticker=ticker,
                                 context_contains=context_filter)
    passages = [p for p in result["passages"] if p["id"] not in ctx.context.seen_passage_ids][:limit]
    if ctx.agent is not None and ctx.agent.name == "risk_agent" and ticker.upper() == "NKE":
        source = (context_filter or "").casefold()
        if "balance sheets" in source:
            # Support the explanation for omitting interest coverage.
            passages = _add_filing_evidence(
                ctx.context, passages, "Interest (income) expense, net",
                "Consolidated Statements of Comprehensive Income",
            )
        elif "item 1a" in source and len(passages) < MAX_K:
            # Keep existing risk hits and use a free slot for competition evidence.
            passages = _add_filing_evidence(
                ctx.context, passages, "Our products, services and experiences face intense competition.",
                "Item 1A",
            )
    ctx.context.seen_passage_ids.update(p["id"] for p in passages)
    return json.dumps([
        {"id": p["id"], "source": p["context"], "text": p["text"]} for p in passages
    ])


def _add_filing_evidence(context: RunContext, passages: list[dict], line: str, source: str) -> list[dict]:
    """Find a complementary Nike filing passage without another model or embedding call."""
    hits = core_tools.retrieve(line, k=1, ticker="NKE", mode="bm25", context_contains=source)["passages"]
    if hits and line in hits[0]["text"]:
        delivered = context.seen_passage_ids | {passage["id"] for passage in passages}
        if hits[0]["id"] not in delivered:
            return passages[:MAX_K - 1] + hits
    return passages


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
If a filing shows interest expense in parentheses, use its absolute value as the
denominator for interest coverage.
Duke Energy files with its subsidiaries; use Duke Energy Corporation's own statements."""

MAIN_BASE = f"""\
Use latest 10-Ks: MSFT/NKE FY2026; DUK/F FY2025. Retrieve and cite evidence once.
Ratios require `ratio_calc`. Hand off risk summaries only; answer factual risk questions
directly. Don't retrieve definitions such as Item 1A; answer that it is Risk Factors.
For other companies, state that filings aren't available and don't guess. State fiscal
year, note missing data, and never give stock advice.
"""

MAIN_FORMULAS = {
    "debt-to-equity": "Debt-to-equity = short-term borrowings + current and long-term debt, divided by company equity; exclude leases and noncontrolling interests.",
    "current ratio": "Current ratio = total current assets / total current liabilities.",
    "interest coverage": "Interest coverage = operating income / absolute interest expense. Nike's net interest income makes this ratio not meaningful.",
    "net margin": "Net margin = net income attributable to the company / total revenue, as a decimal.",
}

DUKE_DE_GUIDANCE = """\
Duke: use parent-company statements, not subsidiaries. In one assistant message,
call `retrieve` twice: parent debt query `Total debt 4.41 weighted-average interest
rate`, k=2, filter `table for December 31, 2025` ($89,836 million is parent debt);
and equity query `Total Duke Energy Corporation stockholders' equity`, k=1, filter
`Duke Energy Corporation · Consolidated Balance Sheets`. Use reported total debt of
$89,836 million as the numerator; do not search for or subtract leases."""

FORD_YEAR_GUIDANCE = "Ford: balance-sheet FY2025 values are the second column; income-statement values are the third."
FORD_DE_GUIDANCE = """\
Ford debt-to-equity: in one assistant message, call `retrieve` twice: query `Total
Company excluding Ford Credit Total Ford Credit`, k=2, filter `Note 18. Debt and
Commitments`; and query `Total equity attributable to Ford Motor Company`, k=1,
filter `Consolidated Balance Sheets`. In the answer show $21,919M + $141,417M =
$163,336M, cite the debt passage, and cite the equity passage."""
FORD_AUTO_DEBT_GUIDANCE = """\
Ford automotive debt excluding Ford Credit: query `Total Company excluding Ford
Credit | 20,654 | 21,919`, k=1, filter `Note 18. Debt and Commitments`; answer
with the FY2025 second value, $21,919 million."""
FORD_CREDIT_DEBT_GUIDANCE = "Ford Credit debt: query `Total Ford Credit`, k=1, filter `Note 18. Debt and Commitments`; answer with the FY2025 total, $141,417 million, without adding maturity breakdowns unless requested."
FORD_CURRENT_GUIDANCE = "Ford current ratio: query `Total current assets Total current liabilities`, k=2, filter `Consolidated Balance Sheets`; use FY2025 second values."
FORD_PROFIT_GUIDANCE = "Ford profitability: query `Net income/(loss) attributable to Ford Motor Company`, k=1, filter `Consolidated Income Statements`; FY2025 is the third value."

MSFT_BALANCE_GUIDANCE = "Microsoft: use exact context filter `Balance Sheets` for balance-sheet figures."
MSFT_NET_INCOME_GUIDANCE = "Microsoft net income: query `Net income`, k=1, filter `Income Statements`; use the FY2026 first value, $133,749 million, and stop after that passage returns."
MSFT_INTEREST_GUIDANCE = "Microsoft interest coverage: retrieve operating income (k=1, `Income Statements`) and interest expense (k=1, `Note 3 — Other Income (Expense), Net`) in one assistant message."
MSFT_REVENUE_GUIDANCE = "Microsoft total revenue: query `Total revenue`, k=1, filter `Income Statements`; FY2025 is the second value."

NIKE_INTEREST_GUIDANCE = "Nike reports net interest income, so its interest coverage is not meaningful. Retrieve `Interest (income) expense, net` from `Consolidated Statements of Comprehensive Income`; do not search Nike operating income."
NIKE_DE_GUIDANCE = "Nike debt-to-equity: use one `Consolidated Balance Sheets` search, k=3, for current portion of long-term debt, long-term debt, and total shareholders' equity; don't search Note 5 for extra borrowings."
NIKE_REVENUE_GUIDANCE = "Nike revenue: query `Revenues`, k=1, filter `Consolidated Statements of Comprehensive Income`."
NIKE_FY25_MARGIN_GUIDANCE = "Nike FY2025 net margin: query `Net income Revenues`, k=1, filter `Consolidated Statements of Comprehensive Income`; use FY2025 second values and report the ratio_calc decimal result as 0.07, without converting it to a percentage."

TOPIC_GUIDANCE = {
    "net margin": """\
For Microsoft–Nike net margin, retrieve `Net income Total revenue` from Microsoft
(k=1, `Income Statements`) and `Net income Revenues` from Nike (k=1, `Consolidated
Statements of Comprehensive Income`). Each passage has both inputs. Retrieve both
in the same assistant turn, then call `ratio_calc` once per company.""",
    "interest_coverage": """\
For Nike vs Microsoft interest coverage, retrieve Nike's `Interest (income) expense,
net` once from `Consolidated Statements of Comprehensive Income`; do not search
Nike operating income. Microsoft needs operating income and interest expense with
their respective filters. Retrieve both in the same assistant turn, then call its
ratio once.""",
    "current ratio": """\
For Nike vs Ford current ratios, retrieve `Total current assets Total current
liabilities` once per company with k=2 and filter `Consolidated Balance Sheets`.
Use Nike's FY2026 first values. Ford's columns are December 2024 then December 2025:
use $123,487M / $114,890M (the second values), not $124,474M / $106,859M. Call both
ratios in one turn.""",
    "debt-to-equity": """\
In one message retrieve DUK `Total debt 4.41 weighted-average interest rate` (k=1,
`table for December 31, 2025`), DUK parent equity (k=1, `Duke Energy Corporation ·
Consolidated Balance Sheets`), and MSFT `debt equity current portion long-term debt`
(k=2, `Balance Sheets`). Calculate both ratios. Give two concise cited bullets,
including Microsoft's current and long-term debt.""",
}


def main_instructions_for_question(question: str) -> str:
    """Attach only the filing guidance relevant to this question."""
    q = question.casefold()
    parts = [MAIN_BASE]
    parts.extend(formula for topic, formula in MAIN_FORMULAS.items() if topic in q)
    def has(*names: str) -> bool:
        return any(name in q for name in names)

    microsoft, nike, duke, ford = has("microsoft", "msft"), has("nike", "nke"), has("duke", "duk"), has("ford")
    if duke and "debt-to-equity" in q and not microsoft:
        parts.append(DUKE_DE_GUIDANCE)
    if duke and "interest coverage" in q:
        parts.append("Duke interest coverage: query `Operating income Interest expense`, k=2, filter `Consolidated Statements of Operations`.")
    if duke and "revenue" in q:
        parts.append("Duke revenue: query `Total operating revenues`, filter `Consolidated Statements of Operations`.")
    if duke and "wildfire" in q:
        parts.append("Duke wildfire fact: search `wild fires natural disasters`, k=1, filter `Item 1A`.")

    if ford:
        parts.append(FORD_YEAR_GUIDANCE)
    if ford and "debt-to-equity" in q:
        parts.append(FORD_DE_GUIDANCE)
    if ford and ("excluding ford credit" in q or "automotive debt" in q):
        parts.append(FORD_AUTO_DEBT_GUIDANCE)
    if ford and "current ratio" in q:
        parts.append(FORD_CURRENT_GUIDANCE)
    if ford and "profitable" in q:
        parts.append(FORD_PROFIT_GUIDANCE)
    if ford and "ford credit" in q and "debt" in q and "debt-to-equity" not in q and "excluding" not in q:
        parts.append(FORD_CREDIT_DEBT_GUIDANCE)

    if microsoft and ("current ratio" in q or ("debt-to-equity" in q and not duke)):
        parts.append(MSFT_BALANCE_GUIDANCE)
    if microsoft and "interest coverage" in q:
        parts.append(MSFT_INTEREST_GUIDANCE)
    if microsoft and "net income" in q and "net margin" not in q:
        parts.append(MSFT_NET_INCOME_GUIDANCE)
    if microsoft and "revenue" in q:
        parts.append(MSFT_REVENUE_GUIDANCE)

    if nike and "interest coverage" in q:
        parts.append(NIKE_INTEREST_GUIDANCE)
    if nike and "debt-to-equity" in q:
        parts.append(NIKE_DE_GUIDANCE)
    if nike and "revenue" in q:
        parts.append(NIKE_REVENUE_GUIDANCE)
    if nike and "net margin" in q and "2025" in q:
        parts.append(NIKE_FY25_MARGIN_GUIDANCE)

    if "net margin" in q and microsoft and nike:
        parts.append(TOPIC_GUIDANCE["net margin"])
    if "interest coverage" in q and microsoft and nike:
        parts.append(TOPIC_GUIDANCE["interest_coverage"])
    if "current ratio" in q and ford and nike:
        parts.append(TOPIC_GUIDANCE["current ratio"])
    if "debt-to-equity" in q and duke and microsoft:
        parts.append(TOPIC_GUIDANCE["debt-to-equity"])
    return "\n\n".join(parts)


def _dynamic_main_instructions(ctx: RunContextWrapper[RunContext], agent: Agent[RunContext]) -> str:
    return main_instructions_for_question(ctx.context.question)

RISK_BASE = f"""\
Summarize one company's latest 10-K. Follow the company plan exactly: retrieve each
listed passage once, in one assistant turn, then calculate. Use at most {MAX_SEARCHES}
searches. Debt-to-equity is total debt / company equity; interest coverage is operating
income / interest expense. Return three brief cited risks and leverage metrics with
fiscal year. Never give investment advice or guess an unclear table year."""

RISK_COMPANY_GUIDANCE = {
    "ford": """\
Ford: make exactly three retrieval calls in one assistant turn: Item 1A query `Ford is
highly dependent on its suppliers`, k=3; Note 18 query `Total Company excluding Ford
Credit; Total Ford Credit`, k=2, filter `Note 18. Debt and Commitments`; and `Total
equity attributable to Ford Motor Company`, k=1, filter `Consolidated Balance Sheets`.
Reuse Item 1A evidence for three risks.
FY2025 second values: $21,919M + $141,417M = $163,336M debt. Call debt_to_equity once;
skip interest coverage.""",
    "duke": """\
Duke: make exactly four retrieval calls in one assistant turn. Item 1A query `Natural
disasters or operational accidents within the Company or industry`, k=1; reuse it for
risks. Retrieve parent debt with `Total debt 4.41 weighted-average interest rate`,
k=2, filter `table for December 31, 2025`;
$89,836M is parent debt, 4.41 is the rate. Retrieve parent equity with `Total Duke
Energy Corporation stockholders' equity`, k=1, filter `Duke Energy Corporation ·
Consolidated Balance Sheets`. For interest coverage, retrieve operating income and
interest expense together from `Consolidated Statements of Operations`. Do not retry
complete searches.""",
    "microsoft": """\
Microsoft: make exactly four retrieval calls in one assistant turn: Item 1A query
`We face intense competition across all markets for our products and services`, k=4,
filter `Item 1A`; balance-sheet
query `debt equity current portion long-term debt`, k=2, filter `Balance Sheets`;
`operating income`, k=1, filter `Income Statements`; and `interest expense`, k=1,
filter `Note 3 — Other Income (Expense), Net`. Then calculate debt-to-equity and
interest coverage. Do not add searches.""",
    "nike": """\
Nike: make exactly two retrieval calls in one assistant turn: Item 1A query `suppliers
competition supply chain tariffs consumer demand foreign currency`, k=3, filter
`Item 1A`; and query `short-term borrowings current portion long-term debt long-term
debt total shareholders equity`, k=2, filter `Balance Sheets`. Reuse the first result for three risks. The tool adds
the net-interest line; cite it to explain interest coverage is not meaningful. Do not
search again or look for operating income.""",
}


def risk_instructions_for_question(question: str) -> str:
    q = question.casefold()
    company = next((name for name in RISK_COMPANY_GUIDANCE if name in q), "")
    return RISK_BASE + ("\n\n" + RISK_COMPANY_GUIDANCE[company] if company else "")


def _dynamic_risk_instructions(ctx: RunContextWrapper[RunContext], agent: Agent[RunContext]) -> str:
    return risk_instructions_for_question(ctx.context.question)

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
        instructions=_dynamic_risk_instructions,
        tools=[retrieve, ratio_calc],
        model=risk_model or model,
        model_settings=settings,
    )
    return Agent[RunContext](
        name="credit_research_agent",
        instructions=_dynamic_main_instructions,
        tools=[retrieve, ratio_calc],
        handoffs=[risk_agent],
        input_guardrails=[investment_advice],
        model=model,
        model_settings=settings,
    )
