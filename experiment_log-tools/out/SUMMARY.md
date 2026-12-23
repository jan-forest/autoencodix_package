# Run summary

Generated 2026-12-23T14:40:26.416Z at commit `b8fc6c125d51d9451955aa94ee4c135cef6306b0`.

Read this page first. Every number names its own source; a number that could not be measured says `unknown` rather than carrying an estimate.

## Cost

| Quantity | Value | Source |
|---|---|---|
| Cost, harness-reported | $47.7338 | measured |
| Cost, recomputed from `pricing.json` | see cost.json | derived |
| claude-haiku-5-5 tokens (in / out / think / cache-read) | 67,611 / 3,085 / 1,931 / 0 | measured |
| claude-opus-5 tokens (in / out / think / cache-read) | 3,300 / 297,289 / 75,469 / 67,900,951 | measured |
| claude-sonnet-5-5 tokens (in / out / think / cache-read) | 14 / 7,108 / 828 / 69,766 | measured |
| API calls (deduplicated) | 346 | measured |

## Time - three buckets, never summed

Agent time and compute overlap whenever a job runs in the background, so a single total would be meaningless.

| Bucket | Work (sum) | Occupied (elapsed) | Source |
|---|---|---|---|
| compute | 189.3 min | 94.2 min | measured |
| data | 1.1 min | 1.1 min | measured |
| other | 0.0 min | 0.0 min | measured |
| agent: model time | 66.6 min | - | measured |
| agent: tool execution | 94.7 min | - | measured |
| agent: active (idle removed) | - | 160.0 min | derived |
| session open (idle included, NOT effort) | - | 2.83 h | measured |

## Jobs and parallelism

| Quantity | Value |
|---|---|
| jobs run | 118 |
| jobs that failed | 13 |
| maximum parallel jobs | 4 |
| concurrency factor | 1.997 |
| share of work with company | 0.631 |
| GPU energy | 56.342 Wh |
| GPU hours | 2.5861 |

## Agent-reported (kept separate from the measured tables)

27 notes, by kind: {"decision": 7, "failure": 1, "fix": 4, "information_gap": 8, "milestone": 3, "observation": 4}

Failure classes: {"numerical": 1}

## Figures

### f1_tokens_by_phase

![f1_tokens_by_phase](figures/f1_tokens_by_phase.png)

Source data: `figures_data/`.

### f2_latency_by_phase

![f2_latency_by_phase](figures/f2_latency_by_phase.png)

Source data: `figures_data/`.

### f3_time_budget

![f3_time_budget](figures/f3_time_budget.png)

Source data: `figures_data/`.

### f4_trials

![f4_trials](figures/f4_trials.png)

Source data: `figures_data/`.

### f6_gpu

![f6_gpu](figures/f6_gpu.png)

Source data: `figures_data/`.

## Verification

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


