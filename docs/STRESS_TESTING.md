# False-positive and false-negative stress test

Version 1.6.0, tested 14 October 2026. **2,736 stress cases**, two independent
fixture seeds, plus 242 automated regression tests. All asserted execution,
copy-control, JSON, timeout and database-preservation checks passed. Known
detection misses and legitimate matches were deliberately retained, not counted
as proof that the detector is perfect.

## What the experiment actually found

| Known fixture history | Cases | Match observations | Interpretation |
| --- | ---: | ---: | --- |
| Independent training, different initialization seeds, three model families | 1,200 | 0 | No unexpected matches in these ordinary controls. Half use the same training data as a reference. |
| Independent rerun of the identical deterministic recipe | 6 | 6 | Legitimate exact-match ambiguity; weights cannot distinguish it from copying. |
| Different seeds trained longer toward the same regression solution | 24 | 24 | Legitimate convergence can cross similarity thresholds. |
| Permitted reuse of one informative shared component, with fresh other weights | 48 | 48 | Partial evidence, not proof that a whole model was copied. |
| Same framework code, fresh trained weights | 24 | 0 | Framework/source reuse does not trigger default weight evidence. |
| Zero-update controls with independently initialized A factors | 48 | 0 | Inactive LoRA updates did not create product-similarity findings. |
| Copied transforms, including trained-weight controls | 720 | 720 | All ordinary transformation cases generated evidence. |
| Larger copied payloads, direct files and layered images | 4 | 4 | Roughly 16 MiB of numeric weights; no maximum-size certification. |
| Deliberate prefix edits against a sampled-only reference | 2 | 0 | Known false negatives, one per seed. |
| Copy among 128 extra same-geometry references and 64 aliases | 2 | 2 | No valid copy lost in the candidate stress case. |
| Fresh model among the same large candidate set | 2 | 0 | No unexpected candidate-set matches. |
| Repeated same-process scans | 128 | 128 | Stable copy findings. |
| Concurrent CLI scans, four workers | 128 | 128 | Expected exit 10, valid JSON, empty stderr. |
| Bounded malformed-input CLI mutations | 400 | — | Valid JSON and empty stderr; errors/inconclusive results were accepted, not accusations. |

**All independent training together: 30 match observations and 1,200 no matches.**
Reporting only the 1,200 no-match controls as “zero false positives” would hide the
30 legitimate matches. If a match were automatically treated as cheating, those
30 and the 48 permitted component cases could cause wrongful accusations. Every
finding keeps the human decision null, cheating unestablished and no automatic
penalty. This policy is tested; it does not guarantee a human cannot misinterpret
the evidence.

Ordinary copying controls: 724 detections, plus two deliberately missed sampled
prefix attacks. Counts are fixture observations, not an estimate of a competition's
population false-positive/false-negative rates. Repeats, aliases, multiple methods
and multiple exports are not independent trained models.

## Fixtures and reproducibility

Seeds 144031 and 244031 control reference weights, training seeds/data, permutations
and fuzz mutations. NumPy gradient descent actually trains a linear model, tanh MLP
and low-rank factor model; each recorded final MSE must be lower than its initial
MSE. No participant training code, pickle, container, SDK gameplay or model service
is executed. These small synthetic models test fingerprint behavior, not Uno,
Bluff or Chess playing strength. Copies of public task models are tested separately.

Transforms cover renamed tensors/metadata, reciprocal factor scaling, paired rank
permutations, invertible factor rotations, small numeric perturbations, transpose,
flatten, lossless float64 NPZ export, actual float16/BF16 safetensors exports,
Docker-save replacement layers and OCI image captures. Copies of the three trained
families are also perturbed/scaled. Larger fixtures hold sixteen 1-MiB tensors.

Fuzz mutations include truncated/invalid safetensors headers, invalid NumPy ZIPs,
ZIP traversal, malformed JSON types, random MessagePack/ONNX/HDF5 bytes,
truncated saved-image archives and malformed GGUF. Each CLI worker has a 20-second
timeout. All 400 returned within their bound with parseable JSON and no stderr;
this is mutation testing, not exhaustive parser/security proof. Existing unit
tests separately cover malicious pickle non-execution, links, expansion limits,
nonfinite numbers, external payloads, overlap/truncation and resource rejection.

Checks use read-only SQLite connections. Hashes confirm indexes remain unchanged
during each check interval; fixture indexing happens between those intervals.
The candidate experiment deliberately creates additional reference records before
capturing the next read-only baseline. Ordinary checks do not call online lookup;
network opt-in/privacy/failure behavior has dedicated regression tests.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python tools/stress_test.py --output docs/reports/stress_v160.json
python tools/stress_test.py --seed 244031 --output docs/reports/stress_v160_seed2.json
python tools/summarize_stress.py docs/reports/stress_v160.json docs/reports/stress_v160_seed2.json --output docs/reports/stress_summary_v160.json
python tools/verify_project.py
```

Machine-readable [aggregate](reports/stress_summary_v160.json),
[first run](reports/stress_v160.json) and [second run](reports/stress_v160_seed2.json)
include every case, seeds, training losses and timings. Single-threaded BLAS avoids
misleading oversubscription in the four concurrent CLI workers.

## Real references and remaining false negatives

The [21-case generated adversarial audit](reports/pentest_v160.json) detects the
previous full-reference algebra, float64, transpose and flatten evasions. Editing
the known prefixes still escapes a sampled-only reference. The
[five-case real public adapter audit](reports/pentest_real_v160.json) detects
original bytes, reciprocal scaling, paired permutation and leading rank-32-to-31
cropping. **Cropping plus four tiny prefix edits still produces no match**, after
removing a rank component and editing four of 972,160 retained values. Cropping
changes the learned update; no task-strength or gateway admission claim is made.

Further misses remain possible: encrypted/reconstructed runtime weights, unseen
models, arbitrary hidden formats, public sample targeting, unsupported factor
labels, quantization/merging/distillation and sufficiently changed weights.
178 shipped LLM identities have sampled-only coverage, so new full-factor methods
cannot automatically repair their weaknesses. Acquire more full references when
practical, retain immutable captures and apply the human review process in
[EVIDENCE.md](EVIDENCE.md). Absence of a match never certifies originality.

## Performance and online validation

The final complete stress runs took 38.902 and 36.316 seconds on this host. Warm direct
4-MB public-adapter scans cost about 45 ms in 1.6.0 versus 20 ms in 1.5.2;
saved-image scans cost about 52 ms versus 27 ms. The new numeric/product methods
add roughly 22–25 ms on these fixtures (about 1.9–2.3 times the earlier scan).
That is measured overhead, not a claim that performance is unaffected.
[Nine-scan medians and scope](reports/performance_v160.json) exclude dependency
startup, database opening and online acquisition. No peak-memory, giant-image,
GPU/VRAM or production-load certification was performed.

Live bounded Hugging Face [discovery](reports/online_discovery_v160.json) and
[verified full acquisition](reports/online_full_v160.json) completed without
failures. The latter indexed two eligible files from one explicit repository,
11,822,561 attempted bytes, reusing verified cache where available. Online indexes
remain private; these runs do not enlarge the shipped corpus or prove exhaustive
Internet coverage. Metadata-only hosting hashes are kept distinct from verified
downloaded payloads. Participant files/hashes are not sent to lookup services.

For SDK intake and release scope, read the
[SDK review](SDK_REVIEW_2026_10_14.md) and [overall README](../README.md).
