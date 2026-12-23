# Reading the cost figures

Prose only. Every quantity is a field in a file the collectors wrote; nothing
here is a number of mine. The three time buckets — agent, compute, data — are
reported separately by the instruments and are not summed here, because the
agent's own working time overlaps with job time whenever a job runs while work
continues.

## What the session cost in model terms is not fully known

`cost.json#tokens.totals_authoritative.cost_usd` and
`cost.json#tokens.cost_usd_recomputed_from_pricing_json` are both **unknown**,
and `tokens.json#reconciliation` is empty, because Claude Code writes the
`cost-state` record that carries the authoritative, billed totals when the
session closes, and this report was produced from inside the open session. This
is the single failing check in `out/verify_report.md`; §9 of [`REPORT.md`](REPORT.md)
says what has to be re-run to clear it, and no figure here stands in for it.

What *is* measured is the per-call lower bound, which excludes billed calls that
leave no assistant record (title generation, the per-turn classifier):
`tokens.json#per_call_lower_bound` over
`tokens.json#n_api_calls_deduplicated` calls. The shape of that lower bound is
worth a sentence on its own: `cache_read_input_tokens` exceeds
`cache_creation_input_tokens` by two orders of magnitude, and `input_tokens`
proper is a rounding error beside both. Nearly the whole input side of this run
was cache reads — the conversation being re-read turn after turn — not fresh
context. Output, in `per_call_lower_bound.output_tokens`, is a small fraction of
either, which is what a long implement-measure-debug session looks like from the
billing side: it is dominated by *re-reading its own history*, not by producing
text.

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

`tokens.json#by_phase["unattributed|claude-opus-5|main"]` holds 4 of the
`n_api_calls_deduplicated` calls, 1.2 % by the count in
`out/verify_report.md` — the calls made before the first `mark_phase.py` call
took effect. The limit is 10 %, so phase marking was done before the work rather
than after it.

## Agent time and compute time overlap, and must not be added

`cost.json#time.agent.from_harness.*` is unknown for the same reason the
authoritative token totals are: those three fields come from the `cost-state`
record. The timestamp-derived substitutes are available instead:
`cost.json#time.agent.from_timestamps.model_latency_s`,
`...tool_exec_s` and `...agent_active_s`. Note that `tool_exec_s` is several
times `model_latency_s` — in this run the agent spent much more wall time
waiting for tools (overwhelmingly: for training jobs) than waiting for the model.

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
their sum means nothing. `session_open_s` — unknown here anyway — would be the
worst of the three to quote, since it counts idle time as effort.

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
