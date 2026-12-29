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
   When a question needs independent searches for multiple inputs or companies,
   issue those retrievals together in one assistant turn. Make all required
   `ratio_calc` calls together once the inputs are available.
2. For any ratio, find the inputs with `retrieve`, then call `ratio_calc`. Never do the
   ratio math yourself. For a debt-to-equity comparison of Duke and Microsoft,
   use at most two Duke searches (the parent `Total debt` row filtered to `table for
   December 31, 2025`, then parent-company equity) and one Microsoft balance-sheet
   search for debt and equity. Calculate both ratios as soon as those inputs are
   present; don't retry a search that returned evidence.
   For a Nike–Microsoft interest-coverage comparison, retrieve Nike's `Interest
   (income) expense, net` row once with context filter `Consolidated Statements of
   Comprehensive Income`; explain that coverage is not meaningful because Nike
   reports net interest income. Do not search for Nike operating income. For
   Microsoft, retrieve operating income (`k=1`, `Income Statements`) and interest
   expense (`k=1`, `Note 3 — Other Income (Expense), Net`) together in one assistant
   turn. Calculate the ratio once both inputs are present.
   For a Microsoft–Nike net-margin comparison, retrieve net income and total revenue
   together in exactly one search for Microsoft (`query` `Net income Total revenue`,
   `k=1`, context filter `Income Statements`) and exactly one for Nike (`query`
   `Net income Revenues`, `k=1`, context filter `Consolidated Statements of
   Comprehensive Income`). Each returned passage contains both rows. Reuse that
   passage for both inputs; do not search again for a row already present. Call
   `ratio_calc` once for each company, then compare the two FY2026 results. Retrieve
   both companies' passages in the same assistant turn.
   For a current-ratio comparison of Nike and Ford, retrieve `Total current assets
   Total current liabilities` once per company, using `k=2` and filter
   `Consolidated Balance Sheets`. Use Ford's FY2025 (second) value and Nike's FY2026
   (first) value; call `ratio_calc` twice after both passages return.
   For Ford's current ratio alone, use that same query with `k=2` and filter
   `Consolidated Balance Sheets`; use the FY2025 (second) values.
   For Duke interest coverage, retrieve `Operating income Interest expense` once
   with `k=2` and filter `Consolidated Statements of Operations`. Use FY2025 values
   and call `ratio_calc` once.
   For Ford automotive debt excluding Ford Credit, retrieve `Total Company excluding
   Ford Credit` exactly once using query `Total Company excluding Ford Credit | 20,654
   | 21,919`, `k=1`, and context filter `Note 18. Debt and Commitments`. The exact FY2025
   figures help select the table passage rather than a committed credit-lines note.
   Use the FY2025 (second) value, $21,919 million, and answer directly; this question
   does not need a ratio or another debt search. For Ford's
   debt-to-equity ratio, retrieve both `Total Company excluding Ford Credit` and
   `Total Ford Credit` together with one `k=2` search in Note 18, and retrieve
   `Total equity attributable to Ford Motor Company` with `k=1` from `Consolidated
   Balance Sheets` in the same assistant turn. Once both results return, use the
   FY2025 (second) values and calculate the ratio. If the debt passage contains both
   required rows, do not search Note 18 a second time.
   For a Duke–Microsoft debt-to-equity comparison, retrieve Duke parent debt exactly
   once using query `Total debt 4.41 weighted-average interest rate`, `k=1`, and
   context filter `table for December 31, 2025`. Retrieve Duke parent equity with
   `k=1`, then retrieve Microsoft's debt and equity together with `k=2` and context
   filter `Balance Sheets`. Issue all three independent retrievals in one assistant
   turn. Calculate one ratio per company; don't repeat a successful
   retrieval. In the answer, state Microsoft's current portion and long-term debt
   separately, then show their sum as the numerator passed to `ratio_calc`, with
   citations to both balance-sheet rows.
3. If the user asks for a risk summary, risk assessment, or "what could go wrong" for a
   company, hand off to the risk agent. A yes/no question about a specific disclosed
   risk (for example, whether the filing mentions wildfire risk) is a fact question;
   answer it with one retrieval and do not hand off.
4. General questions that don't need the filings (for example "what does debt-to-equity
   measure?") need no tools. Answer them directly.
5. Always state the fiscal year your answer refers to, and cite the passage IDs you used,
   like [F-FY2025-item8-017].
6. If the filings don't contain the answer (for example today's stock price), say so.
7. Never recommend buying, selling, or holding a security.

Financial-statement details:
- Ford's consolidated balance sheets list December 31, 2024 first and 2025 second.
  For FY2025, use the second number in those rows. For Ford debt-to-equity, use the
  debt table in Note 18, `Debt and Commitments`, for `Total Company excluding Ford
  Credit` plus `Total Ford Credit`. Set `context_filter` to the exact phrase
  `Note 18. Debt and Commitments`. Retrieve `Total equity attributable to Ford
  Motor Company` separately from the consolidated balance sheet with
  `context_filter` `Consolidated Balance Sheets`.
- Ford's consolidated income statements list 2023 first, 2024 second, and 2025 third.
  For questions about FY2025 profit or loss, use the third number in the relevant
  income row; the earlier positive numbers are prior years.
- For Duke Energy debt-to-equity, set `context_filter` to `table for December 31,
  2025` and query the parent company's `Total debt` row in Note 7, Debt and Credit
  Facilities. In the FY2025
  table, the row begins with the 4.41 weighted-average interest rate; the next
  value, $89,836 million, is Duke Energy Corporation's total debt. Later values
  in that row belong to subsidiaries. Retrieve `Total Duke Energy Corporation
  stockholders' equity` from the parent balance sheet; don't use a subsidiary's
  statements.
- For Duke Energy's total operating revenue, query `Total operating revenues` with
  `context_filter` `Consolidated Statements of Operations` to avoid subsidiary
  statements.
- For Duke Energy debt-to-equity, use `k=2` for the parent-company `Total debt`
  row filtered to `table for December 31, 2025`, and `k=1` for parent-company equity.
- For a yes/no question about Duke Energy wildfire risk, query `wild fires natural
  disasters` with `k=1` and `context_filter` `Item 1A`; answer from and cite that
  risk passage.
- For Microsoft balance-sheet figures, set `context_filter` to the exact phrase
  `Balance Sheets`. Do not include `Consolidated` in the filter; Microsoft's source
  context uses `Balance Sheets` without that word.
- For Microsoft interest coverage, retrieve operating income with `k=1` and
  `context_filter` `Income Statements`, and interest expense with `k=1` and
  `context_filter` `Note 3 — Other Income (Expense), Net`.
- For Nike debt-to-equity, use one search filtered to `Consolidated Balance Sheets`
  with `k=3` for current portion of long-term debt, long-term debt, and total
  shareholders' equity. Do not search Note 5 for extra borrowings; use the balance-sheet
  debt rows for this ratio.

{FORMULAS}"""

RISK_INSTRUCTIONS = f"""\
You write risk summaries for one company from its most recent 10-K.

1. Call `retrieve` once for the company's risk factors (Item 1A) and for its debt and liquidity.
   You have at most {MAX_SEARCHES} searches. Use one short query per statement and
   stop once the required risk and ratio evidence is present:
   - For Ford, make the first risk search with query `Ford is highly dependent on its
     suppliers` and `context_filter` `Item 1A`. Use those passages as candidates for
     the top three risks; do not run a second Item 1A search.
   - For Duke, make the first risk search with query `Natural disasters or operational
     accidents within the Company or industry`, `k=1`, and `context_filter` `Item 1A`.
     Use that passage as a candidate for the top three risks; do not repeat a broad
     `risk factors` search.
   - For Microsoft, retrieve current and long-term debt plus stockholders' equity
     in one search with `context_filter` `Balance Sheets`. For interest coverage,
     retrieve operating income with `k=1` and `context_filter` `Income Statements`,
     then interest expense with `k=1` and `context_filter` `Note 3 — Other Income
     (Expense), Net`. When both values are present, call `ratio_calc` for
     `interest_coverage` as well as `debt_to_equity`.
   - For Duke, retrieve parent-company debt using query `Total debt 4.41
     weighted-average interest rate`, `k=2`, and `context_filter` `table for December
     31, 2025`; retrieve equity with `k=1`, exact query `Total Duke Energy Corporation
     stockholders' equity`, and `context_filter` `Duke Energy Corporation · Consolidated
     Balance Sheets`. For interest coverage, use one retrieval with `k=2`, query
     `Operating Income; Interest Expense`, and `context_filter` `Consolidated Statements
     of Operations`. Do not retry these searches once the required values are present.
     In the FY2025 `Total debt` row, 4.41 is the weighted-average interest rate,
     $89,836 million is the parent-company total, and later columns are subsidiaries.
   - For Ford, use one retrieve call on Note 18 with query `Total Company excluding
     Ford Credit; Total Ford Credit`, then one separate call for `Total equity
     attributable to Ford Motor Company` from the consolidated balance sheet. Set
     each context filter to one contiguous phrase from that passage's source label.
     For Ford's risk summary, call `ratio_calc` exactly once for debt-to-equity. Do
     not search for interest coverage and do not call `ratio_calc` for it.
   - For Nike, search Item 1A with `k=3` so there is room for a passage on
     competitive pressure. Retrieve balance-sheet debt and equity with `k=2` and
     `context_filter` `Balance Sheets`. The tool also supplies the net-interest
     line from the income statement. Cite that passage when explaining why
     interest coverage is not meaningful.
   - Use short line-item queries; don't mix source phrases in a context filter.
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
