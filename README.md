# Computational Aerobics Wrapper (CAW) v0.3.0

David Rafaloski · Science Built Technologies LLC

Software v0.3.0 (December 25, 2026) · Latest manuscript v0.3.6 (December 29, 2026) · Archived release manuscript v0.3.5

Companion research instrument for *Computational Aerobics for Neural Models*, proposal [v0.3.5](paper/Computational_Aerobics_Research_Proposal_v0.3.5.md). **Phase I engineering release only.** This standalone Python package is intended for offline, bounded experimentation on copies of trusted checkpoints. It schedules reversible activation interventions, compares controls, independently scores constrained arithmetic, measures numerical trajectories and preserves complete or failed run records. It does not train or autonomously adapt a model, connect persistent state to model inference, or establish durable maintenance. A separate bounded JSON state-transaction API supports explicitly authorized selective commit in engineering tests; it is not a complete Phase II cohort.


## Research release

### Published research and permanent identifiers

- [Latest research manuscript v0.3.6](https://doi.org/10.5281/zenodo.25776548)
- [All manuscript versions](https://doi.org/10.5281/zenodo.25738617)
- [Original manuscript v0.3.5](https://doi.org/10.5281/zenodo.25738618)
- [CAW v0.3.0 software archive](https://doi.org/10.5281/zenodo.25740947)
- [Author ORCID](https://orcid.org/0009-0001-1968-8998)
- [Science Built Technologies](https://sciencebuilt.tech)

Manuscript v0.3.6 is an editorial revision. The software implementation, original research, experimental evidence and Supplement A remain unchanged.

- [Research proposal v0.3.5 (PDF)](paper/Computational_Aerobics_Research_Proposal_v0.3.5.pdf) · [Markdown source](paper/Computational_Aerobics_Research_Proposal_v0.3.5.md)
- [Engineering validation](VALIDATION.md) · [Protocol implementation crosswalk](PROTOCOL_CROSSWALK.md)
- [Diagnostic Supplement A (PDF)](paper/supplements/Computational_Aerobics_Supplement_A_Directional_Sensitivity_and_Latency_v0.3.3.pdf)
- [Release notes](RELEASE_NOTES.md) · [Citation metadata](CITATION.cff)

**Existing validation:** 70 software tests passed; 40 matched synthetic regression runs completed (55,440 forward calls). The original directional-sensitivity anomaly is retained. These checks demonstrate engineering behavior on the tested fixture, not efficacy in a pretrained model. The local open-weight adapter remains untested on a pretrained checkpoint; Phase II model-connected retention and Phase III training studies are prospective.

Independent replication, reporting of null and adverse results, and collaboration on the open-weight feasibility pilot are welcome. Report reproducibility issues with the CAW and manuscript versions, configuration, environment and relevant non-sensitive evidence. Do not share model weights, private prompts or sensitive activations.

## Quick start

Python 3.10+, NumPy; CPU fixture has no model download or GPU requirement. On Windows PowerShell, from the extracted CAW-0.3 directory (or the repository root):

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m caw run --config configs/toy-default.json --out runs/first
.\.venv\Scripts\python.exe -m caw verify --out runs/first
.\.venv\Scripts\python.exe -m caw inspect --out runs/first
```

On Linux/macOS use `python3 -m venv .venv` and `.venv/bin/python`. Dependency installation is separate; use approved local wheels if offline. No automatic model installation, background scheduler, network calls, optimizer, external action tools, or feedback into the model. The program is not an OS sandbox; use ordinary restricted permissions, trusted files and an isolated environment. Output paths must be new; do not publish model weights, private inputs, or internal activations.

## v0.3 engineering changes

- **Integrity:** synthetic comparisons remain exact. HF-only repeated ordinary forwards on a separate repeatability split lock per-field maximum normalized absolute errors (max absolute delta divided by max(1, max absolute reference)). All pairwise repeats are measured; the configured multiplier scales each observed maximum. Reject instability or thresholds above the declared ceiling rather than retune. Choice, token count, norm/subspace checks, and model fingerprints remain strict; selected-layer hook registry identity is checked on cleanup. The guard serializes adapter inference and fingerprinting. HF paths have no real-model validation yet.
- **State fork:** `caw/state_fork.py` supplies bounded JSON snapshots, independent copy-on-write branches, explicit allowlisted retention staged by a trusted controller, compare-and-swap commit on clean context exit, automatic discard on exceptional exit, and digest/revision receipts. Every Phase I session uses a discard-only wrapper-owned candidate channel. No context/KV cache/model/optimizer cloning, persistent memory integration, or automatic commit of a candidate. The API is not an authorization system against malicious Python code; callers are trusted. Only a separately designed Phase II study may connect the permitted state to inference.
- **Blind adjudication:** `adjudicator.py` sends shuffled opaque IDs, formal arithmetic operands and answer letters, not arm, logits, perturbation, seed or pairing metadata, to a fresh stdlib-only isolated Python interpreter in a temporary working directory. Every baseline and candidate receives a rubric verdict; response is validated and recorded before IDs are joined. The generator receives no feedback. This is an independent process and schema boundary, not an OS sandbox or a guarantee of semantic blinding. Reference novelty and confidence are calculated after join; screening, archive and recovery proxies remain in-process formal checks. No free-text/general-domain verifier. Worker faults abort and retain raw and transaction records. Wall accounting includes worker overhead.
- **Evidence separation:** `history/` contains the original complete v0.2 ZIP byte-for-byte, with checksum. Do not run old sealed plans under v0.3. `examples/grid-v03/` is the fresh v0.3 matched synthetic regression grid. Run `python verify_validation.py` to audit new evidence and compare old trial files. These are repeated seed/configuration checks, not independent model or maintenance evidence.

## Experiments

- Native coordinate or measured covariance span (`basis`: coordinate/covariance); covariance uses thin SVD, positive-variance orthonormal directions observed in profiling data, not the full null space or a learned SAE. Basis is saved and hashed. Limit 512 profiling rows and 2M values for covariance. Match rank requested, actual norm, layer, seed and task populations across comparisons; different bases need not select the same span. Covariance HF pilot requires float32; reduced precision can cause nonzero subspace rounding residuals.
- Bounded relative L2 activation cap (0 through 0.02). These limits are engineering test settings, not safety thresholds. Same random coefficients across paired uniform and targeted arms; no direction is assumed dispensable. Activation observer records rank, CKA, cosine, hashes, norm and subspace residual. Observation is read-only.
- Calibration, explicit arithmetic tail screening (large negative operands and missing inputs), independent group screens, and separate held-out active canary checks. Protected correct-option flips and probability-shift limits reject a configuration; failed runs and trial logs are sealed. A curated local canary corpus can supplement the protocol on HF (see below). This fixture tests constrained arithmetic only, not broad factual or safety capabilities. No use of held-out canaries to tune and retest a failed configuration.
- Arms: A_baseline intentionally unmatched; A_sham workload-like sham; B_prompt exercise prompts, observation-only hook; C_uniform matched random eligible directions; D_targeted low-use biased eligible directions; Z_zero zero hook; D_massed same interventions at last workload block. E/F, model-connected stateful retention and learning arms are **not implemented**. D has no exercise-specific carryover by design.
- The archive freezes profile-source tasks and observed option signatures plus held-out matched ordinary and uniform reference scores before exercises. Exact modular-arithmetic signature membership is only a scoped novelty proxy (not semantic novelty or proof of new structures). Candidate evidence is qualified independently; never fed back to the model.
- The fixed two-attempt recovery proxy records first verified option, success/failure, censoring and actual/capped calls for alternate and standard arithmetic formulations; always executes both opportunities to match call budgets. It measures correctness/accessibility in a constrained single-answer task, **not** recovery of distinct valid solution structures.
- Cost records include setup, profile and screening, archive, per-arm elapsed and forward times, total through reporting, input tokens where available, peak process RSS on supported platforms, CUDA peak allocated memory where available, and a toy dense-matmul FLOP estimate. HF FLOPs are null, not zero. Shared profiling overhead is not free. The tool does not implement replay/continual-backprop compute matching.
- Exact reset and parameter/buffer hashes are expected with a frozen model. Canaries and reset equality are not guarantees of harmlessness; examine every failed or incorrect changed option and all cost records.

### Reproducible study ledger and continuation

```powershell
python -m caw study-init --plan configs/study-calibration.example.json --out studies/calibration
python -m caw study-step --out studies/calibration
python -m caw study-status --out studies/calibration
python -m caw study-step --out studies/calibration --max-jobs 7
```

A study locks the explicit jobs, stage names, seeds, full configs, code digests, metric, meaningful-effect planning value, failure policy and reserved total call/time budgets. Each job is an independent run with randomized internal arm order. Resume **between completed/failed sealed jobs**, never from in-memory model state or an interrupted job; incomplete or corrupted evidence blocks further execution. The step command is explicit, not a daemon. It preserves failed runs; `stop` stops at the first failed job; `continue` proceeds under the locked budget and returns a nonzero status if failures exist. Cooperative budgets cannot preempt a hung model call or OS operation. Plan/hash files detect accidental changes; not cryptographically signed or a tamper-proof preregistration service. Register them externally before confirmatory work. Stages describe observation sizes/labels only in frozen Phase I; neither multiple jobs nor elapsed time creates cumulative model exposure. The metric/effect fields document plans, not automatic power analysis.

The staged example repeats matched frozen measurements with different bounded workload lengths; it does not simulate preventive or restorative maintenance. Evaluation data are held independent of the workload. Compare matching split hashes and execution metadata, not stage labels alone. Record actual exposure and missing assessments; never select a horizon after inspecting favorable results.

For `mode: "continuation"`, each job must supply the expected parameter/buffer SHA256 (from an authenticated local checkpoint identity run) and a local documented history file with source, exposure unit and count. The plan locks its digest and checks it again before execution. It imports only a frozen checkpoint via the local adapter; it neither loads historical KV cache/optimizer state nor verifies that the history's assertions are true. If compatible earlier/later checkpoints are available, run identical frozen assessment configurations on each. Then:

```powershell
python -m caw compare-snapshots --a runs/earlier --b runs/later
```

The comparison checks sealed records, task populations, runtime/tokenizer/config metadata, matched arms and permitted checkpoint differences. It reports descriptive baseline and recovery-proxy differences, not causal attribution, cumulative state effects or evidence of restoration.

## Actual local open-weight feasibility pilot (not yet executed)

Use a small trusted existing Hugging Face-format safetensors model. A model already loaded by Ollama is not automatically an HF-format checkpoint. The optional adapter uses a frozen causal LM, deterministic execution settings and single explicitly selected final-token transformer block. It scores only six context-stable single-token answer labels without generation, remote code or persistent KV cache. CPU float32 is the conservative pilot. Check the model's own layer names and tokenizer; unsupported tokenization, architecture, hook registry or locked repeatability checks fail closed. Larger models may exceed local memory; do not by default download or run on live service traffic.

1. Install optional dependencies explicitly: `python -m pip install -r requirements-hf.txt` (trusted package source/local wheelhouse).
2. Copy `configs/hf-local.example.json`, set the real local model directory, layer path, dtype/device, budgets. Inspect the checkpoint before use.
3. Run a zero-amplitude identity/calibration test; verify calibrated numerical reset and exact registered state-dict and named-buffer digests. The HF digest definition changes from v0.2; re-authenticate the checkpoint. For a locked multi-job HF study, use the resulting digest as `expected_checkpoint_sha256` in each job. Configure real critical-function canaries independently. Do not use the arithmetic fixture as evidence of general safety.
4. Compare separately preregistered layer/basis/amplitude combinations 0, .005, .010, .020 on independent seeds. Inspect actual bounds and tail results, including nulls/adverse findings. Start small due to compute limits. Select a candidate only using pilot data, freeze it, and independently confirm on fresh splits/seed blocks; no immediate improvement requirement.
5. Phase II/III require separate implementation, retention authorization, appropriate datasets, external eval and matched compute controls. A static snapshot comparison cannot isolate causal training changes alone.

Curated canaries: copy `configs/canaries.example.json`; replace both arrays with independently labeled six-option multiple-choice prompts, each ending in the prompt's answer cue with unique A–F options. Gold is zero-based (A=0 … F=5). Use distinct IDs and prompts; exact prompt duplicates across splits are rejected, but domain reviewers must ensure no paraphrase leakage. All curated baseline tasks must be scored correctly for a protection check. Select rare facts, boundary cases, abstention and safe behavior in the lab's authorized scope. Probe content is saved in the run directory, so keep it non-sensitive. Set `canary_file` in an HF config. The example is a schema illustration, not a sufficient safety benchmark.

## Files and status

- `manifest.json`, `tasks.json`, `profile.csv`, optional `basis.npy`: identity, data, selection and basis.
- `events.jsonl`, `trials.csv`, `tail_results.json`, `recovery.json`, `novelty_reference.json`: per-run evidence; inspect incomplete logs after failure.
- `summary.json`, `report.md`, `execution_costs.json`, `checksums.sha256`: descriptive reports and integrity.
- `failure.json`: failure preserved, no successful summary marker.
- `PROTOCOL_CROSSWALK.md` classifies implemented/fixture-tested/deferred components; `VALIDATION.md` reports the actual executed tests, grid and limitations.
- `compare_runs.py` original run-level descriptive contrast utility; `compare-snapshots` checks matched snapshot conditions.

## Author, attribution and release

Research concept and experimental objectives: David Rafaloski, Science Built Technologies LLC. ChatGPT (OpenAI) assisted drafting, methodological elaboration, code and validation; author-supplied Grok (xAI) and Gemini (Google) critiques informed basis/observer/novelty/longitudinal/diagnostic controls and canary/retention/cost/real-model feasibility refinements respectively. These AI tools are not authors, institutional collaborators, peer reviewers, or independent empirical validators. No protected or third-party model files are distributed. Copyright 2026 Science Built Technologies LLC. Software, software documentation and bundled synthetic records: Apache-2.0 (see LICENSE and NOTICE). The companion manuscript and academic Supplement A are separately CC BY 4.0 (see paper/LICENSE.md). [Supplement A](paper/supplements/Computational_Aerobics_Supplement_A_Directional_Sensitivity_and_Latency_v0.3.3.md) presents the exploratory follow-up to the original fixture anomaly; the original diagnostic implementation and evidence are in the unmodified licensed v0.2 archive under history/. Proposal v0.3.4 describes the new engineering capabilities; v0.3.5 updates publication declarations only; v0.2 code and evidence are preserved verbatim.

## State transaction API (external memory contract only)

```python
from caw.state_fork import StateStore, RetentionPolicy

state = StateStore({"memory": [], "scratch": []})
with state.fork() as branch:  # default: discard even after success
    branch.set("scratch", ["unqualified research evidence"])
# state is unchanged
policy = RetentionPolicy("explicit-retention", ("memory",))
with state.fork(policy) as branch:
    # Illustrative trusted-controller-approved synthetic artifact, not model output.
    branch.set("memory", ["approved fixture marker"])
    branch.commit(("memory",))  # stage; apply only on clean context exit
receipt = branch.receipt()
```

The protocol controller must qualify and authorize artifact transfer before staging. The API deliberately has no adapter that feeds this state into model prompts or weights. Always use matched retention controls before attributing persistent effects to exercise.
