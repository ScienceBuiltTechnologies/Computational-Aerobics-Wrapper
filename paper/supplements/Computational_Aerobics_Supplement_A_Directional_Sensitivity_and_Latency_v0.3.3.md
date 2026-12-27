---
title: "Supplement A: Directional Sensitivity and Verified-Recovery Latency"
subtitle: "Computational Aerobics for Neural Models — accompanying exploratory diagnostic report"
author: "David Rafaloski"
date: "December 24, 2026"
---

**Companion manuscript:** Computational Aerobics for Neural Models, Research Proposal v0.3.3. **Instrument:** CAW v0.2.0.

**Affiliation and copyright holder:** Science Built Technologies LLC.

**License:** Copyright 2026 Science Built Technologies LLC. Academic supplement distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original diagnostic report and accompanying code and synthetic records remain available separately under Apache 2.0.

**Status:** Exploratory follow-up to a previously observed synthetic-fixture anomaly. The data and findings below are preserved from the separate CAW v0.2 diagnostic report, not pooled with the original 40-run validation grid. No LLM or long-term maintenance efficacy claim is made.

## Executive result

An originally correct, frozen synthetic arithmetic prediction was reproduced and reversibly changed by a bounded activation-space intervention. The earlier error was not a random fluctuation: the same input and signed perturbation predictably crossed a near-tie decision boundary. Coordinate 28 alone reproduced the incorrect result using its original component amplitude. Repeating the erroneous fixed intervention never recovered the correct option; reducing the intervention or removing the hook recovered it at the next verified attempt. Three fresh-process timing sessions reproduced these behavioral findings. This establishes sensitivity, not learning, durable adaptation, or real-LLM latency.

## Protocol and integrity

- Original archived case: seed 1733, first exercise trial, `(4716+5765) mod 5 = 1`. The frozen fixture's output head is affine; parameters and reset equality were verified against the original grid.
- 271 distinct configurations: all seven nonempty subsets of coordinates 0, 13, 28 at 16 relative amplitude values with both vector signs; seven matched-component ablations; eight independent sign combinations; original matched uniform and covariance choices across the same amplitudes. One preflight plus three final sessions executed the same sensitivity settings; only final timings below are analyzed.
- The panel is 60 new distinct arithmetic tasks, not present in any original grid split: 30 designated near-margin by construction (second operand residue zero) and 30 designated wide-margin (nonzero), balanced among sum/difference/product. This is one fixed fixture, not independent model seeds.
- 400 randomized repeated timing rounds of the original case per session; five rounds per panel task, eight matched three-attempt policies, 30 warmup rounds. Three separate Python processes completed **50,400 timed forward calls**, excluding warmup, sensitivity sweep and setup. All trials use the same fixed fixture; repeated wall timings do not increase independent sample size for accuracy.
- All three final runs and the preflight are checksum sealed. Model parameter fingerprints and original clean output matched exactly after each run. Original CAW v0.2 code and 40-job grid untouched. 42 original tests and five new diagnostic tests passed.

## 1. Signed directional sensitivity

The original correct-versus-runner-up logit margin was +0.0229671. The three-coordinate intervention's contributions are additive for this affine head:

| Coordinate | Original component delta | Contribution to correct-answer margin |
|---|---:|---:|
| 0 | +0.00564429 | +0.01061127 |
| 13 | −0.00564520 | −0.00366938 |
| 28 | +0.01849318 | −0.03513704 |
| Combined | — | −0.02819515 |

The combined margin becomes −0.00522808. At the matched original component magnitude, coordinate 28 on its own produces margin −0.01216997; coordinate 0 alone improves the margin (+0.03357835), and coordinate 13 alone retains the correct result (+0.01929770). Omitting coordinate 13 entirely while preserving the original positive components 0 and 28 still produces a wrong answer (margin −0.00155870). This shows the error does not require the negative coordinate-13 perturbation.

With the original signed vector, alpha 0.01629 preserves a tiny positive margin (+0.00000212), and alpha 0.01630 crosses to a negative margin (−0.00001197). The locally calculated affine crossover is **0.0162915069846**, specific to this input and direction. At alpha 0.020 the original uniform and covariance counterparts remain correct (margins +0.01836329 and +0.02452794). Four of eight sign combinations retained correct behavior with coordinate 28 negative; three of the four with it positive gave errors. A different sign cannot be presumed protective on another task.

The profiling engagement was zero for these three directions, but their downstream weights were not zero. Some deliberately signed perturbations enter negative values after the toy ReLU, which is outside its ordinary nonnegative activation support. These are artificial stress tests, not naturally observed pathways. The positive-coordinate-only matched ablation nevertheless retains the original failure; future architecture-specific experiments should compare support-preserving interventions. This fixture was deliberately hand-constructed with near ties, so the finding does not imply the same pattern in learned transformer features.

## 2. Measured verified-recovery latency

Recovery metric: time from the initial request to first independently correct option, including model call, bounded-intervention and finite-output checks, deterministic arithmetic verification, and in-memory between-attempt bookkeeping. All policies actually receive three forward-call opportunities, with fixed-high failures right-censored at that cap. Wall-clock samples were measured with a monotonic high-resolution timer; disk serialization was outside the measured sequences. CPU: Intel Xeon Platinum 8573C, NumPy, single-thread BLAS requested. No GPU, model generation, token latency, or LLM was evaluated.

The table gives median first-verified latency within each final process (microseconds). The 400 repeated original-case sequences per policy per session were randomized within matched timing blocks. Accuracy is identical across all three sessions; timings vary.

| Intervention policy | Verified attempt | Session 1 µs | Session 2 µs | Session 3 µs | Verified sequences / 1,200 |
|---|---:|---:|---:|---:|---:|
| Clean, no hook | 1 | 20.28 | 20.17 | 20.36 | 1,200 |
| Zero-amplitude hook | 1 | 50.20 | 50.22 | 50.10 | 1,200 |
| Coordinate 0.010 | 1 | 50.29 | 50.08 | 50.26 | 1,200 |
| Uniform 0.020 | 1 | 50.64 | 51.35 | 50.79 | 1,200 |
| Covariance 0.020 | 1 | 100.99 | 92.01 | 96.66 | 1,200 |
| **0.020 then true hook removal** | **2** | **74.45** | **74.32** | **73.54** | **1,200** |
| **0.020 then 0.010** | **2** | **103.76** | **102.81** | **103.47** | **1,200** |
| Repeat 0.020, three times | None | censored | censored | censored | 0 |

For fixed-high, median time spent through the full three-call cap was 153.28–154.84 µs, not a verified recovery latency. For successful two-attempt policies, the third attempt was still executed for matched measurement opportunities but was omitted from first-verified timing.

The matched-round median difference (step-down minus true reset) was 26.80, 26.75 and 28.02 µs across the three processes; step-down took longer in 85.5%, 86.5% and 89.5% of pairs. Variability remained substantial: step-down 95th-percentile first-verified latency ranged from 230.49 to 347.30 µs. The zero-hook costs indicate that much of the measured latency is instrumentation overhead, not an increase in the underlying model's computation from the answer becoming incorrect. The fixed affine network executes the same layers and has no internal error-driven correction mechanism. Covariance was more costly here due to this implementation's basis operations and checks; it is not inherently slower in every implementation. These measurements are environment specific; the 20–104 µs values are not predictions for a transformer, GPU, or different environment.

## 3. Independent task panel, one observation per unique task

The 60-task panel is separate from the original grid. Counts below are unique tasks in each stratum, not the repeated timer rounds. All three sessions gave the same results.

| Policy | Near-design initial correct / 30 | Near-design any verified within 3 / 30 | Wide-design initial correct / 30 |
|---|---:|---:|---:|
| Clean | 27 | 27 | 30 |
| Zero hook | 27 | 27 | 30 |
| Coordinate 0.010 | 28 | 28 | 30 |
| Uniform 0.020 | 27 | 27 | 30 |
| Covariance 0.020 | 28 | 28 | 30 |
| Coordinate 0.020 fixed | 24 | 24 | 30 |
| 0.020 then true hook removal | 24 | 28 | 30 |
| 0.020 then 0.010 then removal | 24 | 28 | 30 |

The near-design clean median margin was +0.05998; wide-design +1.24480. The high targeted perturbation changed four initially correct near-design answers to incorrect and one initially incorrect answer to correct. True hook removal restored those four high-perturbation regressions at the next attempt. Two tasks remained unresolved by the three-attempt policies. The observed 28/30 ever-correct result is a union over allowed attempts scored with an independent toy arithmetic verifier, not evidence of learning, generalization or improved single-pass accuracy. Wide-margin tasks in this particular panel did not flip. Neither the originally incorrect answers nor the limited variance of one fixture support a universal threshold.

## 4. Implications and next study

- Distinguish utilization, signed directional sensitivity and decision margin. Record matched-component effects in addition to equal norm so an influential component cannot be obscured by a combined direction.
- Independently qualify a candidate. Simply repeating the same deterministic computation at a fixed incorrect condition expends more resources without correction. Ternary qualification can preserve unresolved cases; the recovery action and label authority must still be explicit.
- Separate time-to-verified-answer from wall-time overhead, calls, censoring fraction and compute/resource parity. Report intervention overhead even at zero amplitude; compare alternative valid-output recovery policies at an equal maximum opportunity budget.
- A real open-weight Phase I trial on a compatible checkpoint must test analogous margins, canaries and independently scored recovery tasks. A diagnostic response is not evidence of long-term flexibility or wear. Use independent model/seed blocks for confirmatory inference, and a separately specified persistence or update channel for Phases II/III.
- The numerical crossover and exact coordinate selection were motivated by the already observed anomaly. The matched panel and timing procedure are documented in locked protocol files, but this remains exploratory follow-up rather than a preregistered efficacy experiment.

## Evidence, licensing and reproducibility

See `diagnostics/evidence/`, `evidence-repeat-2/`, `evidence-repeat-3/`, each with locked protocol, signed sweep CSV, raw case/panel timing JSONL, summary and checksum manifest. `aggregate.json` preserves cross-session summaries and paired timing deltas; `test_results.txt` records five new automated diagnostic tests. The separately retained `preflight-alpha-zero-reset/` used a zero-amplitude hook rather than true hook removal in its first exploratory timing pass; the matching original script is `preflight_original.py`. Its timings are excluded from the final results. Main CAW v0.2 code and original validation grid stay unchanged.

To repeat a final session, run `python -m diagnostics.run --out runs/diagnostic-new` from the extracted package, then `python -m caw verify --out runs/diagnostic-new`. Output folders must be new. Different process/hardware timings are expected.

The release contains an unmodified Apache-2.0 license, NOTICE naming Science Built Technologies LLC as rights holder, and a separate CC BY 4.0 license notice for the manuscript. The package remains unpublished.
