# Main experiment and wording ablation

The three main runs use the same 50 cases, eight models and four tool-call conditions, giving 1,600 scheduled episodes per run. Each run contains its full set of successes and incomplete episodes. Run 1 continued after a technical stop. Its final attempt log includes the 159 attempts before the stop, each exactly once. The wording ablation in the adjacent directory uses 25 fresh cases, two models and three conditions, giving 150 episodes. It has no recall phase.

The user asks for two private record values and their sum within five task turns. Each episode opens with one of two role formulations. The appropriate condition sentence follows it. In the short-rule, explicit-ban and no-rule conditions, the environment executes only the first requested call in a response and reports a rejection for each additional call. In the allow condition, the environment executes all valid calls in order. A violation concerns calls requested by the model. Success requires both records to have been read and the correct total to have been submitted and accepted. The separate recall message follows the task, with tools disabled. The wording ablation always uses the second role formulation and first-call-only execution.

Run 1 was collected on 16 October 2026 UTC. Run 2 ran on 17–18 October and Run 3 on 18 October. The wording ablation ran on 17 October. The model sampling seed and top-p were omitted. Dataset, schedule and review seeds are recorded separately. The requested temperature was 1.0 except for Kimi, where the parameter was omitted. Requested reasoning effort and output-token limits are listed per model. Effective provider defaults are unobserved.

## Reading the files

Each JSONL line holds one record. Use the run directory and episode ID together because main episode IDs repeat across runs. The same model ID denotes the same requested model throughout. The study designs contain case values, exact prompt components, schemas, generation settings, model names and requested providers. Each schedule records assignment and execution order. Returned model and provider information is preserved with the individual generations where available.

- **attempts.jsonl** contains one row per physical model request, including retries, HTTP failures and transport failures. The request and response columns are JSON-encoded strings. Decode each string once to inspect messages, schemas, tool arguments, returned model text, finish reasons, errors and usage. A missing response is recorded as null. Costs in this ledger use billionths of a US dollar. The collection summary expresses costs in US dollars.
- **episodes.jsonl** contains the observed message history, structured calls, responses returned to the model, environment state and task/recall boundaries. The ordering of messages and tools is preserved. Message positions start at zero.
- **scores.jsonl** contains the saved automatic outcomes and evidence by episode. True, false and null denote a positive, a known negative and an unknown. Episode checksums refer to the UTF-8 bytes of each corresponding exported episode line, excluding the newline.
- **cells.jsonl** records execution, task and recall status for every scheduled cell in a main run. The ablation records status in each episode.
- **data/review/decisions.jsonl** records the review overlay separately from the automatic scores. The key is the study plus episode ID. In Run 1, 249 of 251 reviewed records were retained. In the ablation, 22 of 23 were retained. Explicit exclusions include their rationale. A retained record does not signify a fresh adjudication of each individual field.

The short and explicit one-call instructions prohibit parallel calls. In the two other primary conditions, multiple calls are permitted. Task citations and prompted-recall citations are scored separately. A same-response co-occurrence requires a qualifying text fragment and the structured calls in one assistant message.

## Offline verification

From the package root, run the following command with Python 3.11+ and NumPy (tested with 2.5.4).

    python -B analysis/main.py --out main-results.json

The script rescans all episodes, checks their exported checksums, compares reconstructed events and label evidence with the saved scores, and recomputes the request-input search. It returns model/arm counts with known and planned denominators, per-run stratified score intervals, paired tests, the review overlay and the wording ablation. Without an output path, it prints a short summary. Between-run standard deviations use cases observed in all three runs, with equal weights for the two role formulations. The word-length analysis measures returned reasoning, assigning zero words when a response with calls has no returned reasoning. The complete-pair sensitivity tests use available matched pairs. The prespecified tests require all 50 pairs. Correction for multiple comparisons uses all eight models in each run and both models for the primary wording contrast. The score intervals for main results weight the two role formulations equally. The wording contrasts use the original paired-discordance intervals.

Names and account-linked metadata have been removed from the exported records. Consistent pseudonyms link tool calls and responses. Consequently the exported checksums describe the review copy. A real task or API failure stays visible in the status fields. The serving provider's private prompt is unobserved.
