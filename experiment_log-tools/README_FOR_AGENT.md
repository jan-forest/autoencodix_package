# Logging: what you must call, and what you must not touch

This directory is **protected code**. Call these scripts; do not modify them, and
do not write to anything under `out/`. Everything here exists so that the cost
and resource numbers of this experiment are measured rather than authored.

**You produce events. You never report aggregates.** The collectors compute every
total. If a quantity cannot be measured it is reported as `unknown` — there is no
"estimated". Do not put a token count, a duration, or a cost figure in any file
you write: cite `out/cost.json#field` instead.

---

## 1. Mark the phase you are in — before you start the work

```bash
python experiment_log-tools/mark_phase.py A_context_warmup --why "reading the paper and the reference code"
python experiment_log-tools/mark_phase.py B_core_implementation --why "architecture, loss, trainer"
python experiment_log-tools/mark_phase.py C_test_improve_tutorial --tag 6.1 --why "reference comparison"
```

| Phase | Covers |
|---|---|
| `A_context_warmup` | reading the paper and reference repo, `AGENTS.md`, the Supervisix tutorial; inspecting the data; designing the subset |
| `B_core_implementation` | architecture, loss, trainer, config, pipeline, up to the first working `run()` |
| `C_test_improve_tutorial` | tests, debugging, the evaluation blocks, tutorial, docs, reporting |

Rules:

- The **first** `mark_phase.py` call comes before any other action of the run.
- Mark **before** doing the work, never retrospectively. API calls that fall
  outside every segment are reported as `unattributed`, and `verify.py` **fails
  the run above 10 %**.
- Re-entry is expected: when debugging sends you back to implementation, mark
  `B_core_implementation` again. Each re-entry is a new segment.
- Inside phase C, pass `--tag 6.1|6.2|6.3|6.4` so each block's cost is separable.

---

## 2. Start every job through `run.py` — there is no other way

```bash
python experiment_log-tools/run.py --category ae_training --label mymodel_seed7 --tag 6.1 -- \
    python experiments/scripts/train.py --seed 7 --device cuda
```

Everything after `--` is your command, run unchanged. The wrapper records the
job, starts the GPU sampler, and writes the timing. `trials.csv` is **generated
from** this log — never append to it.

Categories (anything else is rejected): `env_setup`, `data_fetch`,
`data_prepare`, `ae_training`, `ae_evaluation`, `test_suite`,
`notebook_execution`, `collect_verify`.

- **Run on `cuda`.** `--device cpu` is refused on this machine unless you pass
  `--cpu-reason "<why>"`, which is recorded and appears in the report.
- **Jobs tagged `6.1`, `6.3` or `tutorial` must run alone**, because their
  timings are claims. The wrapper refuses to start one while another job runs.
  For the `6.2` sweep, parallel runs are allowed and every job that had company
  is flagged.
- **Put the `job_id` that `run.py` prints into the run's record in
  `metrics.json`.** `verify.py` fails the run if a result there has no matching
  `job_id`, because that would mean the job bypassed the wrapper.

---

## 3. Record observations with `note.py`

This is the **only** channel for anything you observed yourself. It is stamped
`source = reported_by_agent` and is reported in its own section, never merged
into the measured tables.

```bash
python experiment_log-tools/note.py --kind failure --failure-class api_misuse \
    --job-id mymodel_seed7-1a2b3c4d \
    --text "<what broke, in one line>"
python experiment_log-tools/note.py --kind fix --fix-attempt 1 --text "<what you changed>"
python experiment_log-tools/note.py --kind information_gap --text "<what the paper did not state>"
```

Kinds: `failure` (needs `--failure-class`), `fix`, `decision`, `dead_end`,
`information_gap`, `ask_human`, `milestone`, `observation`.

Failure classes: `data_handling`, `api_misuse`, `shape_mismatch`, `numerical`,
`convergence`, `dependency_env`, `test_failure`, `resource`, `other`.

Record a `failure` as soon as it happens and a `fix` with `--fix-attempt` when
you respond to it. **The run stops if the same failure survives 5 substantively
different fix attempts** — the counter is how that is seen.

---

## 4. Finish the run with the collect step

```bash
python experiment_log-tools/mark_phase.py --end --why "work finished"
python experiment_log-tools/collect/build_report.py
python experiment_log-tools/collect/make_figures.py
python experiment_log-tools/collect/verify.py
```

**`verify.py` exiting 0 is part of the definition of done.** If it fails, fix what
it names and run it again; do not edit the logs to satisfy it. Put its summary
(`out/verify_report.md`) into your `REPORT.md`.

---

## 5. What you write, and what is written for you

| Written by the tooling — do not touch | Written by you |
|---|---|
| `out/phases.jsonl`, `out/jobs.jsonl`, `out/notes.jsonl` (hash-chained) | `experiments/<experiment>/NOTES.md` |
| `out/cost.json`, `out/tokens.json`, `out/jobs_summary.json` | `experiments/<experiment>/REPORT.md` |
| `out/trials.csv`, `out/figures*`, `out/SUMMARY.md` | `experiments/<experiment>/cost_interpretation.md` |
| `out/environment.json`, `out/verify_report.md` | `metrics.json` (your evaluation code writes it — include `job_id`) |

The three logs are **hash-chained**: each record carries the hash of the one
before it, so editing, reordering or appending a row by hand breaks the chain
and the collectors refuse to aggregate it. This is checked, not assumed.

`cost_interpretation.md` is where your reading of the cost numbers goes. It is
prose only. Every quantitative claim in it and in `REPORT.md` must cite a field,
for example "`cost.json#jobs.concurrency_factor_total`". A number that appears
in your prose but in no machine-written file is a defect.

---

## 6. Time: three buckets that are never summed

`cost.json` reports **agent**, **compute** and **data** separately, and
`work_seconds` (the sum of job durations) separately from `occupied_seconds` (the
elapsed union). When jobs run in parallel the first exceeds the second, and both
overlap the agent's own working time. Do not add them together, and do not
describe one as the other.

One figure in `cost.json` is a trap worth naming: `session_open_s` is how long
the session was *open*, idle included. It is not working time and must not be
reported as effort.
