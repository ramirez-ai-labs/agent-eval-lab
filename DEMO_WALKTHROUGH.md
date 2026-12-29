# Five-minute OpenAI portfolio walkthrough

Use this script to show the function-calling demo and the recorded agent-eval trace in one short screen share.

## Before recording

1. Follow the [function-calling demo setup](https://github.com/ramirez-ai-labs/openai-foundations/tree/main/function-calling-demo#run-in-5-minutes). Start its FastAPI backend and React frontend before the recording; keep the terminal output out of view.
2. Open the demo at `http://localhost:3000`.
3. Open the [recorded Duke Energy trace](https://github.com/ramirez-ai-labs/agent-eval-lab/blob/main/README.md#a-recorded-trace) and the [OpenAI reference results](https://github.com/ramirez-ai-labs/agent-eval-lab#openai-reference-run) in separate tabs.
4. Keep the API key in the backend environment. Do not show `.env` or terminal history.

## Talk track

### 0:00–0:30 — Frame the demo

**Show:** the function-calling demo page.

**Say:** “I’m showing two parts of building an agent experience: the tool round trip the user sees, and the trace checks that tell us whether the agent behaved correctly. I’ll start with a small Responses API demo, then show a real evaluated run.”

### 0:30–1:45 — Run a function call

**Do:** enter `What's the weather in Paris?` and select **Send**. Point to the final response and the `get_weather` call with its arguments and sample result.

**Say:** “The model requests `get_weather` with Paris as the location. FastAPI dispatches that call to a local function, sends its result back to the Responses API, and returns the final answer with the tool call visible. The sample function returns fixed demo data; it does not contact a weather service.”

### 1:45–2:20 — Show where the cycle lives

**Do:** briefly open `backend/openai_client.py` in the `openai-foundations` repository. Point to the initial `client.responses.create`, local function dispatch, and the follow-up request using `previous_response_id`.

**Say:** “The browser only talks to FastAPI. Tool schemas and execution stay on the backend, and the API key stays there too. The loop has a five-turn cap so the example has a clear stopping condition.”

### 2:20–3:55 — Show an evaluated agent trace

**Do:** switch to the Duke Energy trace visual in `agent-eval-lab`.

**Say:** “This is a recorded risk-summary run. The advice guardrail passes, the credit research agent hands off to the risk agent, and the risk agent retrieves four filing passages. It then calls the ratio calculator for debt-to-equity and interest coverage. The result is a cited FY2025 summary with ratios of 1.73 and 2.37. All ten checks for this case pass.”

**Point to:** the handoff, retrieval count, ratio calls, final answer, token totals, and `10 / 10 checks pass` badge.

### 3:55–4:35 — Put the trace in suite context

**Do:** switch to the OpenAI reference results table in the README.

**Say:** “The same behavior checks run across 36 reference cases. All 36 pass their applicable checks. The reference records 122,782 tokens total, 58.9% fewer than the previous committed run. That gives us a measurable check on both behavior and usage.”

### 4:35–5:00 — Close

**Say:** “The function-calling demo shows how a model and a tool complete one interaction. The eval lab shows how to test the choices, handoffs, safety checks, evidence, and token use across a suite. Together they show the path from a runnable API example to behavior that can be measured and reviewed.”

## If the live demo fails

Do not spend the walkthrough debugging. Show the function-calling demo’s [preview](https://github.com/ramirez-ai-labs/openai-foundations/blob/main/function-calling-demo/assets/demo-preview.svg), explain that the weather tool returns sample data, and continue to the recorded trace.
