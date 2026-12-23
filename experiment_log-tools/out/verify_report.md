# Verification report

Generated 2026-12-23T14:25:07.995Z at commit `4f1515b1ae070120a0cbc13ce40c5df51b86da2e`.

**Result: FAIL**

| Check | Result | Detail |
|---|---|---|
| hash chain intact: phases.jsonl | pass |  |
| hash chain intact: jobs.jsonl | pass |  |
| hash chain intact: notes.jsonl | pass |  |
| no timestamp in the future | pass |  |
| unattributed API calls <= 10% | pass | 4/342 = 1.2% |
| authoritative token totals are complete | **fail** | no cost-state record found |
| every value carries source+method | pass |  |
| every metrics.json run has a matching job_id | pass |  |
| no cpu job on a CUDA machine without a reason | pass | [] |
| timing-claim jobs (6.1/6.3/tutorial) ran alone | pass | [] |

## Failures

- no cost-state record was found, so there are no authoritative token totals; only the per-call lower bound is available

## What this does and does not establish

It establishes that the logs were produced by the instruments, in order,
and that no reported value lacks a provenance. It does not establish that
the scientific conclusions are correct - only that the cost and resource
numbers behind them were measured rather than authored.
