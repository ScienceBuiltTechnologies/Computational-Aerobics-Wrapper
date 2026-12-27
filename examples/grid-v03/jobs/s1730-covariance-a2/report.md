# CAW v0.3 — isolated Phase I experiment

Status: **COMPLETED**. This is a feasibility run, not evidence of durable learning.
Adapter: `synthetic-frozen-mlp`; seed: 1730; schedule: [5, 11, 16, 20].
Forward calls: 1386; model input tokens (HF only): 0.
Basis: covariance; wall seconds through measurement: 0.852; held-out canary regression: none observed in tested probes.

| Arm | Exercise trials | Exercise accuracy | Changed | Verified changed | Held-out before | Held-out after | Reset | Extra forwards |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| D_massed | 24 | 100.0% | 0 | 0 | 100.0% | 100.0% | match | 52 |
| B_prompt | 24 | 100.0% | 0 | 0 | 100.0% | 100.0% | match | 52 |
| A_sham | 24 | 100.0% | 0 | 0 | 100.0% | 100.0% | match | 52 |
| A_baseline | 0 | — | — | — | 100.0% | 100.0% | match | 0 |
| C_uniform | 24 | 100.0% | 0 | 0 | 100.0% | 100.0% | match | 52 |
| Z_zero | 24 | 100.0% | 0 | 0 | 100.0% | 100.0% | match | 52 |
| D_targeted | 24 | 100.0% | 0 | 0 | 100.0% | 100.0% | match | 52 |

| Matched contrast | Accuracy difference (points) | Verified-changed count difference |
|---|---:|---:|
| D_targeted minus C_uniform | +0.00 | +0 |
| D_targeted minus B_prompt | +0.00 | +0 |
| D_targeted minus D_massed | +0.00 | +0 |
| Z_zero minus B_prompt | +0.00 | +0 |

## Interpretation
- Frozen, reset inference: exact toy equality or locked baseline-calibrated HF agreement with exact option, token, parameter and hook invariants is expected. Do not interpret reset agreement as lasting improvement.
- The toy fixture is hand-constructed for validating the instrument. HF mode uses constrained option scoring on synthetic arithmetic only.
- 'Verified changed' means a new correct option relative to that paired baseline, not novel science or a new learned representation.
- Conditional probabilities are normalized across only six answer choices; they are not unrestricted language-model confidence.
- Eligibility is conditional on the sampled profiling/calibration/tail checks. Finite canaries do not establish safety or rare-feature dispensability.
- Costs include profiling, screening, basis fit, archive and observer overhead; the model/arm totals are descriptive, not a proven FLOP-equivalent comparator.
- Recovery assay is a two-attempt constrained arithmetic/paraphrase proxy; archive signatures are exact arithmetic references, not verified structural novelty.
- C/D/B/Z use identical exercise tasks and paired baseline calls; A_sham uses separate workload-like prompts; A_baseline is intentionally unmatched.
- Massed vs scheduled runs are reset and have no carryover mechanism; this release cannot demonstrate a lasting schedule effect.
- No statistical significance or causal generalization from a single seed. Replicate before drawing inferences.
- Read-only observer records cosine, activation rank, CKA and selection concentration. These are diagnostics, not truth tests.
- Exercise and paired baseline choices are independently scored by a fresh blinded arithmetic subprocess. Novelty and probability metrics are joined afterward. Screening, archive and recovery proxies remain local arithmetic checks.
- Explicit JSON state forks are discarded during all Phase I sessions. They do not clone the model, enable persistent state, or implement a model-connected retention cohort.

See summary.json, manifest.json, profile.csv, trials.csv, and events.jsonl for exact records.
