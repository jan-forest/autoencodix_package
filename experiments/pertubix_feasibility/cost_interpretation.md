# Reading the cost figures

Prose only. Every quantity is a field in a file the collectors wrote; nothing
here is a number of mine. The three time buckets — agent, compute, data — are
reported separately by the instruments and are not summed here, because the
agent's own working time overlaps with job time whenever a job runs while work
continues.

## What the session cost

`cost.json#tokens.totals_authoritative.cost_usd` gives the billed total, from
the `cost-state` record Claude Code writes when the session closes. (While the
session was open that record did not exist, so the totals were `unknown` and
`verify.py` failed on them; the collectors were re-run afterwards and the check
passes. `cost.json#tokens.cost_usd_recomputed_from_pricing_json` stays at a
total of 0.0 with `None` per model, because no pricing table was supplied to
recompute from — it is not a second opinion on the billed figure.)

Three models appear in `tokens.json#totals_authoritative.by_model`, not one. The
work itself ran on `claude-opus-5`; `claude-haiku-5-5` and `claude-sonnet-5-5`
carry small token counts with no cache reads to speak of — the auxiliary calls
(title generation, per-turn classification) that the collector's own explanation
names as billed calls without assistant records.

The shape of the Opus totals is worth a sentence. `cacheReadInputTokens` exceeds
`cacheCreationInputTokens` by two orders of magnitude, and `inputTokens` proper
is a rounding error beside both: nearly the whole input side of this run was the
conversation being re-read turn after turn, not fresh context. All of the cache
creation is in `cacheCreationEphemeral1hInputTokens`, none in the 5-minute
bucket. `outputTokens` is a small fraction of either input figure. That is what a
long implement-measure-debug session looks like from the billing side — dominated
by re-reading its own history rather than by producing text.

`tokens.json#reconciliation` quantifies why the per-call series must not be used
for totals: `output_tokens.missing_pct` is about 8 %, `cache_creation_input_tokens`
about 10 %, and `input_tokens` about 99 %, because the auxiliary calls leave no
assistant record to count. `cost_state_is_stale` is `false`, so the totals are
final. The per-call series in `tokens.json#per_call_lower_bound` is still the
right instrument for *shares* between phases, which is what the next section
uses it for.

## Where the model effort went, by phase

`tokens.json#by_phase` splits the calls across the three phases, and the shape
matches how the work actually went. `A_context_warmup` is the cheapest of the
three in calls and output, which is as it should be: reading the paper, the
reference implementation and the base classes is comparatively little model
work. `B_core_implementation` carries the largest `output_tokens` per call —
writing six new modules is output-heavy. `C_test_improve_tutorial` has by far the
most `calls` and the most `cache_read_input_tokens`, substantially more than the
other two together.

That last fact is the honest summary of this run: **testing, measuring,
debugging and writing it up cost more model effort than designing and writing the
code**. The reproducibility defect alone — found in phase C, diagnosed, fixed,
and paid for with a re-measurement of two whole blocks — accounts for a visible
part of it. Anyone budgeting a re-implementation from the "write the
architecture" step will underestimate it by roughly the ratio these phases show.

`tokens.json#by_phase["unattributed|claude-opus-5|main"]` holds the calls that
fall outside every phase segment: 8 of 346, 2.3 % by the count in
`out/verify_report.md`, against a limit of 10 %. Those are the calls before the
first `mark_phase.py` call took effect and the few after `mark_phase.py --end`
that wrote up this report. Phase marking was therefore done before the work, not
reconstructed after it.

## Agent time and compute time overlap, and must not be added

Two independent readings of the agent bucket are available, and comparing them
is instructive. The harness measures
`cost.json#time.agent.from_harness.api_duration_s` and
`...tool_duration_s`; the collector derives
`cost.json#time.agent.from_timestamps.model_latency_s` and
`...tool_exec_s` from the transcript timestamps. The two tool figures agree
closely, which is reassuring. The two model figures do **not**:
`from_harness.api_duration_s` is substantially larger than
`from_timestamps.model_latency_s`, because the harness counts all billed API
time including the auxiliary calls that leave no assistant record to timestamp —
the same gap `tokens.json#reconciliation` shows on the token side. Where they
disagree, the harness figure is the one to quote.

Both readings agree on the point that matters: tool time is far larger than model
time. In this run the agent spent most of its wall time waiting for tools —
overwhelmingly for training jobs — not waiting for the model.

`cost.json#time.compute.work_seconds` is the sum of job durations and
`...occupied_seconds` the elapsed union of them;
`cost.json#jobs.concurrency_factor_total` is almost exactly 2, and
`cost.json#jobs.share_of_work_with_company` says what fraction of job-seconds had
another job running alongside. Both follow directly from one decision: the §6.2
sweep is the only block where the requirement document permits parallel runs, and
it was run four-at-a-time, while every §6.1, §6.3 and tutorial job ran alone
because their timings are claims (`out/verify_report.md` checks this, and the
check passes). So the compute bucket's two numbers differ by a factor of two *by
design*, and reporting the larger as "how long the experiment took" would be
wrong by that factor.

`cost.json#time.agent.from_timestamps.agent_active_s` and
`cost.json#time.compute.occupied_seconds` overlap heavily: jobs ran in the
background while the next step was being prepared. Neither contains the other and
their sum means nothing. `cost.json#time.agent.from_harness.session_open_s` is
the largest single number in the file and the worst of all of them to quote: it
is how long the session was *open*, idle time included, and it exceeds
`from_harness.tool_duration_s` by a wide margin. It is not effort, and this
report does not use it as such.

## Where the compute actually went

`cost.json#jobs.by_category` is the useful breakdown.
`ae_training.work_seconds` dwarfs every other category, and its
`concurrency_factor` is the only one above 1 — again the §6.2 sweep.
`notebook_execution.work_seconds` covers four executions of the tutorial, three
on GPU (two of them discarded: one to clean up warning noise, one to re-measure
after the reproducibility fix) and one on CPU to establish the runtime the
requirement document asks about; `data_prepare` and `data_fetch` are negligible
beside both, because the subset is small and is built once and cached.
`test_suite.work_seconds` is small in absolute terms — the fast suite is cheap,
which is why it could be run before and after every substantive change.

`cost.json#gpu.gpu_hours` and `cost.json#gpu.energy_wh` put the whole experiment
— 118 jobs by `out/jobs_summary.json`, including the 13 that failed — at a
couple of GPU-hours and an energy figure in the tens of watt-hours. For
perspective on the honesty of the exercise rather than its scale: the
re-measurement forced by the reproducibility defect cost a visible slice of that
total, and was still cheap compared with publishing a pipeline whose runs cannot
be reproduced.

## The 13 failed jobs

`out/jobs_summary.json` records 118 finished jobs of which 13 failed. They are
not noise to be apologised for: they are the two notebook executions that died on
the hardcoded directory name and the shared `DataConfig`, the first block-6.4
attempt that passed positional indices where sample ids were wanted, and the
debugging runs around them. Each is matched by a `failure` or `fix` note in
`out/notes.jsonl`, and the requirement document's rule — five substantively
different fix attempts on the same failure and the run stops — was never
approached; no failure needed more than one fix.
