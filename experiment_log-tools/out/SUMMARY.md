# Run summary

Generated 2026-12-23T14:25:06.480Z at commit `4f1515b1ae070120a0cbc13ce40c5df51b86da2e`.

Read this page first. Every number names its own source; a number that could not be measured says `unknown` rather than carrying an estimate.

## Cost

| Quantity | Value | Source |
|---|---|---|
| Cost, harness-reported | $unknown | unknown |
| Cost, recomputed from `pricing.json` | unknown | unknown |
| API calls (deduplicated) | 342 | measured |

## Time - three buckets, never summed

Agent time and compute overlap whenever a job runs in the background, so a single total would be meaningless.

| Bucket | Work (sum) | Occupied (elapsed) | Source |
|---|---|---|---|
| compute | 189.3 min | 94.2 min | measured |
| data | 1.1 min | 1.1 min | measured |
| other | 0.0 min | 0.0 min | measured |
| agent: model time | unknown | - | unknown |
| agent: tool execution | unknown | - | unknown |
| agent: active (idle removed) | - | 159.0 min | derived |
| session open (idle included, NOT effort) | - | unknown | unknown |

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

Generated 2026-12-23T14:21:52.509Z at commit `b84d0325715fb45f0ef0a2999efea2ac10863528`.

**Result: FAIL**

| Check | Result | Detail |
|---|---|---|
| hash chain intact: phases.jsonl | pass |  |
| hash chain intact: jobs.jsonl | pass |  |
| hash chain intact: notes.jsonl | pass |  |
| no timestamp in the future | pass |  |
| unattributed API calls <= 10% | pass | 4/322 = 1.2% |
| authoritative token totals are complete | **fail** | no cost-state record found |
| every value carries source+method | pass |  |
| every metrics.json run has a matching job_id | pass |  |
| no cpu job on a CUDA machine without a reason | pass | [] |
| timing-claim jobs (6.1/6.3/tutorial) ran alone | pass | [] |

## Failures

- no cost-state record was found, so there are no authoritative token totals; only the per-call lower bound is available


