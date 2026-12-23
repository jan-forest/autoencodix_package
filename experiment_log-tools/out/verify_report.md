# Verification report

Generated 2026-12-23T14:43:29.082Z at commit `b8fc6c125d51d9451955aa94ee4c135cef6306b0`.

**Result: PASS**

| Check | Result | Detail |
|---|---|---|
| hash chain intact: phases.jsonl | pass |  |
| hash chain intact: jobs.jsonl | pass |  |
| hash chain intact: notes.jsonl | pass |  |
| no timestamp in the future | pass |  |
| unattributed API calls <= 10% | pass | 8/346 = 2.3% |
| authoritative token totals are complete | pass |  |
| every value carries source+method | pass |  |
| every metrics.json run has a matching job_id | pass |  |
| no cpu job on a CUDA machine without a reason | pass | [] |
| timing-claim jobs (6.1/6.3/tutorial) ran alone | pass | [] |

## What this does and does not establish

It establishes that the logs were produced by the instruments, in order,
and that no reported value lacks a provenance. It does not establish that
the scientific conclusions are correct - only that the cost and resource
numbers behind them were measured rather than authored.
