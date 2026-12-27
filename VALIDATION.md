# CAW v0.3 engineering validation

**Science Built Technologies LLC · December 25, 2026**

CAW v0.3.0 is a separate research development release. No v0.2 code or experimental record was edited. The complete original licensed archive is included in `history/` with SHA-256 `06d0b9234520a728c4741be3e67f2355c2cf81d0c5b107c045851201897177b6`. Its original 42-test suite, five diagnostic tests, 40-run grid and later directional/latency diagnostics remain historical evidence associated with CAW v0.2. Do not pool the repeated grids.

## Test results

| Check | Actual result |
|---|---:|
| Inherited software tests | 42 passed |
| Additional v0.3 contract/integration tests | 28 passed |
| Total v0.3 tests | 70 passed |
| Fresh locked matched NumPy runs | 40 completed |
| Forward calls (fresh grid) | 55,440 |
| Exact fixture reset and parameter fingerprint checks | 40/40 runs |
| Trial CSV identical to corresponding v0.2 run | 40/40 |
| Arm metric records identical to v0.2 | 40/40 |
| Discarded state transaction receipts | 960 |
| Blinded choice receipts, including paired baselines | 11,520 |
| Incorrect changed exercise choices | 2 (same case, targeted and massed arms) |

The 40-run grid repeats the original five seeds (1729–1733), two representation bases, and four caps (0, .005, .010, .020). This is an engineering regression comparison, not independent replication across models. Each completed job has a checksum manifest. All trial CSVs are byte-identical to the corresponding original v0.2 records. The original seed-1733 coordinate cap .020 anomaly remains present: the targeted and massed arms each score 23/24 versus uniform 24/24. The two recorded errors concern the same task, not two independent adverse discoveries. They remain epistemically invalid outcomes, but they are not discarded as evidence.

## Contract coverage

- Exact toy checks reject even tiny numerical changes. Injected repeatability drift tests verify bounded HF comparison calibration, strict choice/token identity, rejection beyond its prespecified ceiling, nonfinite state and unstable choices. These are simulated observations, not measurements of hardware nondeterminism or a pretrained checkpoint.
- A fake hook-layer registry verifies normal and exceptional cleanup, leak poisoning, exclusion of concurrent adapter use, guard requirement and detection of foreign hook registry changes. This does not validate PyTorch's particular runtime or prove arbitrary model state isolation.
- Bounded JSON state branches use immutable snapshots, validated copies, exact digest/revision comparison, explicit retention-key allowlists and a staged commit applied only on clean context exit. Tests cover separate copies, unauthorized or out-of-scope commits, exceptions after staging, stale-branch conflicts, invalid values and post-stage mutation. All actual Phase I branches discard. There is no model-connected state retention, KV-cache fork or training.
- Actual isolated Python subprocess calls independently judge both paired answers using formal integer arithmetic. Packets contain opaque shuffled IDs, operation/operands and answer letters only; receipts precede the private mapping join. Tests reject unblinding fields, missing/duplicate receipts, a changed worker digest, injected timeout and worker failure. The failed-run test retains the raw generation record and discard receipt, with no completed summary. The original local scorer remains available as a legacy comparator; exercise grading in the new engine uses blinded receipts. Screening, archive and recovery proxies remain in-process arithmetic checks.
- `verify_validation.py` independently audits the new sealed grid, packet and receipt digests, receipt-before-join order, complete mapping, discard digests/revisions, exact fixture comparisons and trial CSV equivalence to the nested original archive.

## Latency and overhead

On this CPU execution environment, the sum of measured run wall times through measurement was **34.00 s**; the sum of fresh-process blind adjudicator batch wall times was **24.86 s** for 960 batches (about 25.9 ms/batch). The latter includes subprocess startup, serialization, validation and cleanup. The figures are descriptive, not isolated causal runtime benchmarks; startup overhead is amortizable in a larger batch, provided blinding and independence are preserved. Model forward counts remain unchanged; extra adjudication cost is not free. This experiment does not rerun the v0.2 verified-recovery latency diagnostics or estimate real-model latency.

## Remaining gate

No PyTorch/Transformers/Safetensors installation, GPU, or authorized pretrained checkpoint is available in this execution environment. The updated HF hook registry and calibrated reset path therefore require an actual local open-weight pilot. Use a trusted small local safetensors checkpoint and explicit layer path, CPU float32 where feasible, 0/.005/.010/.020 caps, repeatability-only calibration data, held-out canaries and exact registered-state fingerprints. The v0.3 HF fingerprint includes named buffers as well as state_dict; authenticate it again before locking a study. A matching fixture result or contract test is not an LLM feasibility result. No stateful Phase II or Phase III efficacy claims are made.

## Reproduction

From the extracted CAW-0.3 directory:

```sh
python -m unittest discover -s tests -v
python -m caw study-status --out examples/grid-v03
python verify_validation.py
python -m caw study-init --plan configs/study-grid-validation.json --out runs/new-grid
python -m caw study-step --out runs/new-grid --max-jobs 40
```

The original release can be extracted separately and its historical evidence checked under its own version. New blind IDs, event bytes and wall times are intentionally not deterministic; numerical fixture trial CSVs are. The original and fresh grids are independently sealed and must remain separate.

Copyright 2026 Science Built Technologies LLC. Apache-2.0.
