# SHAR Web

Pranav Birari's hosted task console and TypeScript port of the Self-Healing Agent Runtime. The original Python package runs separately. The [hosted release](https://shar-pranav.pranav22171629.chatgpt.site) uses an HTTP worker. This standalone checkout uses Next.js to run the same application, API handler and SHAR modules on your machine. Deployments are managed separately from this repository.

## Start

Use Node 24. From the repository root, run

```powershell
cd web
npm ci
npm test
npm run typecheck
npm run dev
```

Open [127.0.0.1:3000](http://127.0.0.1:3000). To test a production build, stop the development server and run `npm run build` followed by `npm start`. Both servers bind to the loopback interface. The tests make no live model calls.

## Operation

- Choose an example, edit it, and run it. For text tools, put the data after a colon or attach a TXT, CSV, JSON, MD, TSV or LOG file. Prompts are limited to 12,000 characters and attachments to 60,000 characters.
- The built-in tools perform read-only calculations, unit conversions, statistics, table summaries, CSV to JSON, JSON formatting and text processing including simple log severity counts. Extractive summaries select sentences from the original. Basic numbers use JavaScript floating point. A verification badge means the specific output check passed. For instance a calculator checks finite numeric output, while a JSON formatter compares parsed data. These checks cannot establish that a user intended the selected operation.
- Test recovery injects one transient failure before a built-in tool runs. The Recovery lab exposes 17 individual scenarios, including an unsafe timeout, first-attempt success and unchecked output. Compare policies runs three fresh instances and keeps their traces together. The three sample runs on an empty workspace execute in the browser and do not enter personal history. A 0 ms duration means the clock did not advance during the operation.
- Benchmark calls use simulated delay accounting. The tests compare status, verification verdict and attempt count against the 64 outcomes in tests/python-reference.json, extracted from the Python release. Matching fixtures do not imply equivalence for arbitrary workloads. The adaptive guard can veto a retry when consecutive failure categories and messages match. Memory observes outcomes only.
- Auto selects a built-in tool first. If the user has connected a Gemini key, other prompts can invoke a bounded planner with up to three model requests and two allowlisted computations. Direct Gemini mode skips tools. Generated answers remain unverified. There is no system shell, arbitrary code execution, browsing or account automation.
- Google model access is optional. Use Settings to supply a temporary key. It is held in React memory, forwarded to the server for model discovery or requests, and sent to Google using an API header. Disconnect or refresh to clear it. Model requests can incur charges. API adapter tests use a simulated transport.
- Run history stores the latest 20 prompts, workflow inputs, results and traces in sessionStorage for this tab. The raw attachment is not saved separately, but its content may appear in answers. Clear history before sharing your screen. Do not include secrets in prompts. The server has no application database or persistent credential store.

## Code map

The page and results views live in app/. The backend route is app/api/run/route.ts. The task parser, model adapter, fault scenarios and recovery state machine live under lib/shar/. The workspace artwork uses a static projected particle sheet in app/wave.tsx. The activity effect uses projected curves in app/orb.tsx. Font and UI library notices are in public/THIRD_PARTY.txt.

## Workflows and export

Use Workflows to run two to five registered read-only commands with up to 12,000 input characters. Each step receives the preceding output as data. A transient fault can be injected once at the selected step to exercise retry isolation. A failure or inconclusive check stops the chain. An unchecked step keeps the overall result unverified. The workflow never invokes Gemini. On the Compact table example both steps have structural checks. The contact list example shows why an unchecked result still needs review.

The POST route accepts the new actions `samples`, `compare` (integer scenario ID) and `workflow` (input, commands and one-based faultAt inside flow, with 0 for no injection). Run history can filter by result, search by ID or policy, remove individual runs and export a filtered JSON snapshot. Do not put secrets in input. The model key stays out of built-in requests. The workspace runs deterministic tasks, workflows, demonstrations and benchmarks on the device via the same modules used by the server API. They remain available if the server disconnects after the workspace finishes loading. A new page load still needs the server.

The benchmark retains the 16-workload reference corpus and four original configurations. Timeout is a separate demonstration. Memory remains observational. Tool verification is scoped to the displayed condition. A finished model answer and a correct tool call are separate claims.

Under Recovery, an optional expected output adds an exact text check to a built-in tool. SHAR trims outer whitespace on both sides. A mismatch does not repeat an already executed operation. The expectation appears in history and trace downloads. Gemini outputs remain unverified.

## Gemini availability

Settings selects a versioned Flash model when one appears in model discovery. The availability of any individual model depends on the provider. SHAR online refers to the SHAR endpoint. Provider errors include the upstream status and optional retry delay, with no raw upstream body or API key in the trace. Reconnect after refreshing the page. A model can be changed directly on a failed run. Use Edit task to reattach a file.

Backup is off by default. To opt in, select a different backup model and approve the cost prompt for that run. If the first generation returns HTTP 500, 502 or 503 without a positive Retry-After, SHAR can make one new direct call to the approved model. It sends the original input, including any attachment, without planner tools. Both requests may be billable. A timeout, network interruption, rate limit or prior tool call prevents automatic fallback. Model answers remain unverified. The dispatch safety rules and benchmark corpus are unchanged.

In Recovery lab select Gemini outage and press Simulate outage. The comparison runs the same HTTP error classifier and backup policy as a model request with fixed local inputs. It compares no backup, a sample text answer from the backup, and two unavailable models. This demonstration is separate from the 16 benchmark cases. The optional backup never sends data in this simulation.

## Live answers

The dashboard defaults to live answers. Select Streaming reply in Recovery lab to test delivery and cancellation with a fixed sample and no provider key. A partial preview never becomes a saved answer. A finished model answer is still unverified. Stop waiting preserves the draft and requests cancellation. An already submitted call can still complete and incur a charge.

Each generation has a 45-second deadline. In Auto, a tool call can lead to the next generation with a fresh deadline. The browser stops waiting for the entire run after 150 seconds. The time bar measures elapsed time against the current limit. Turn off Live answers under Settings for providers that only return complete answers. Quick reply is an optional per-run choice that asks for concise text and skips planner tools. It also sets low thinking on explicitly supported models. It does not guarantee a particular response time.

Clients requesting application/x-ndjson receive request, tool and text updates followed by a terminal result or failure. Model jobs use Gemini's streamGenerateContent with SSE for this mode. The reader keeps signatures on the server for tool continuation and skips thought parts. Missing final status, an invalid stream, timeout or cancellation never triggers an automatic paid retry. Existing JSON clients and built-in tools keep their single-response contract.

The stop control stays above the live preview. Escape stops the wait when menus and dialogs are closed. Local demonstrations never use a provider key. A model task never uses a demonstration as a substitute answer.

## Troubleshooting Gemini

1. Choose Connect Gemini and Load models. SHAR reads up to ten pages of the model list. Listing models alone cannot confirm generation.
2. Choose Test reply to send a single fixed Quick reply prompt through the selected transport. It can incur a charge. It skips tools, draft data, history and backup models. A received reply confirms that a complete text response arrived. It does not establish correctness.
3. After a timeout or interrupted stream, the previous call may still finish. Check the last result before sending a new request. For a streaming problem, turn off Live answers and try a separate check. If a model is unavailable, choose another from your account. Observations are scoped to the model and transport, and clear on disconnect or reload.
4. The workspace identifies local commands before submission. With no key a plain greeting opens the built-in guide. With a connected key, a greeting defaults to Quick reply at the review step. No prompt is sent until approval.

The worker sends a blank keep-alive line every eight seconds during live requests. An empty line indicates transport activity only and never counts as model output. Rate-limit advice honors the longer of Retry-After and a structured provider retry delay. Upstream error text and metadata are excluded.
