# Three-minute demo · Pranav Birari

## 0:00–0:40 · Show the failure

Open Recovery lab. Select Attempt 1 and point to ConnectionError. Explain that the inventory operation is safe to repeat. The runtime waits 20 ms before the second attempt. Select Attempt 2 to show the 24 returned records. Expand a log row to connect the attempt to the run ID.

## 0:40–1:15 · Show why a retry can be dangerous

Choose Duplicate dispatch risk and run it. The same kind of connection error could mean the dispatch succeeded but its receipt was lost. A second request could send another parcel. The policy blocks the retry even with retries remaining.

## 1:15–1:45 · Separate execution and correctness

Run Incomplete batch. The callable returns normally, but the check expects 24 records and receives 23. Explain why the UI reports a completed execution and failed verification. Then run Backup inventory to demonstrate a separately verified fallback.

## 1:45–2:20 · Show the agent boundary

Run the scripted agent. It can read batch 7 only. One agent tool call causes two runtime attempts. The tool verifies its read. The agent separately requires the answer 24 and evidence of a verified tool call. A model that guessed the number would fail the goal check. Explain that Gemini can replace the planner while the runtime keeps authority over retries.

## 2:20–3:00 · Present the trade-off

Run Benchmarks. Standard SHAR produced five verified results compared with two on a single attempt. The adaptive guard used 23 attempts instead of 27 but missed one recovery. Select Delayed recovery, click Compare policies and open the Standard and Adaptive traces. Two identical errors are evidence of a persistent outage, but they cannot predict the next attempt with certainty.

## Questions to expect

- **What heals?** A failing task can recover by retrying or switching to a configured fallback. The runtime does not rewrite its own source.
- **Where is the AI?** Gemini can plan the tool call and final response. The offline planner follows a scripted path. Failure classification, recovery gates and this demo's verifiers are deterministic.
- **What if a timeout occurs?** A worker can still be running. The default policy refuses a timeout retry without explicit safety authorization.
- **Is the improvement statistically generalizable?** No. These are selected failure cases. Future evaluation needs representative workloads and repeated measurements with real service latency and cost.
- **How would you debug a failed run?** Export the JSON, locate the correlation ID and inspect the first failure, the selected action, the final result and the verification reason in order.

## Résumé bullet

Built a Python agent runtime with permission-checked tools, bounded retries, fallback execution and output verification. Developed a React trace dashboard and compared four configurations across 16 controlled workloads, increasing verified outcomes from 2 to 5 relative to single-attempt execution.
