# Verification report

Current 1.6.0 evidence methods and FP/FN validation are documented in [EVIDENCE.md](EVIDENCE.md) and [STRESS_TESTING.md](STRESS_TESTING.md). Earlier release results below remain dated history.

Retested 10 October 2026 using Python 3.11.7, NumPy, h5py 3.16.0, ONNX 1.23.2 and MessagePack 1.2.3. No submitted policy, model pickle or SDK gameplay code was executed.

## Functional and adversarial checks

97 unittest tests passed in 4.049 seconds. Coverage includes exact copies, numerical reserialization/name/order/endianness changes, near weights, partial reuse, independent initialization, source similarity, ZIP repacking, extensionless PyTorch storage, game/FOSS/self-match filters, SDK exemptions, read-only checks and JSON/exit contracts.

Saved-image tests exercise Docker-save and OCI formats, layer replacement, deleted files/directories, opaque whiteouts, member ordering, internal file/directory links, escape rejection, gzip, explicit/whole-root scope, config corruption, OCI content hashes and cross-team image indexing. Numeric Flax MessagePack tests cover repacking, small noise, unsupported extensions, duplicate maps, object dtypes and false shapes. Plain numeric CSV tests cover reserialization to NumPy, irregular/header/comment/nonfinite input and the size cap. Cheat MLP JSON tests cover formatting/generation changes, invalid dimensions/weight counts/types, duplicate keys and metadata exclusion. A Go policy rename test verifies source matching. Other adversarial cases cover malicious pickle non-execution, NumPy object arrays/allocation bounds, ZIP traversal/duplicates/expansion/depth, safetensors overlap/truncation, low-entropy blocks, external ONNX/HDF5 payloads, malformed notebooks and LFS pointers.

## Corpus reproducibility

All 49 pinned sources rebuilt from hash-verified cached archives. An independent second rebuild matched the complete ordered logical source, artifact, origin and feature rows against the delivered database, including numerical samples and provenance, in 10.5654 seconds. Counts: {'sources': 49, 'artifacts': 5652, 'origins': 8210, 'features': 90490}. Every newly selected prominent asset was independently checked against its pinned hash and fingerprint origins. Network acquisition time is excluded.

## Real checkpoint bytes and performance

| Case | Size | Outcome | Time |
| --- | ---: | --- | ---: |
| Docker-save fixture with real uno .pt checkpoint | 9,666,560 bytes | review_required | 0.133286 s |
| Docker-save fixture with real bluff .msgpack checkpoint | 430,080 bytes | review_required | 0.013497 s |
| Real Bluff MessagePack renamed/repacked | 410,090 bytes | review_required | 0.015981 s |
| OCI fixture with real Bluff checkpoint | 430,080 bytes | review_required | 0.019385 s |
| untouched uno SDK ZIP | 37 source exemptions | inconclusive | 0.086848 s |
| untouched bluff SDK ZIP | 27 source exemptions | inconclusive | 0.054648 s |
| Real uno pickle_final.csv reserialized | 7,987,432 bytes | review_required | 0.063555 s |
| Real bluff internal/neural/model.json reserialized | 47,148 bytes | review_required | 0.015939 s |
| Real Bluff JSON policy small weight perturbation | 31,669 bytes | review_required | 0.014985 s |
| Real bluff internal/nn/model.json reserialized | 156,195 bytes | review_required | 0.016747 s |
| Prominent dsbarik UNO checkpoint in saved-image fixture, renamed | 174,080 bytes | review_required | 0.019949 s |

Container archives were constructed according to Docker-save/OCI formats using real indexed checkpoint bytes. Real Bluff MessagePack/JSON payloads were renamed/repacked and detected by full tensor values. The real UNO numeric Q-table was converted from CSV to float64 NumPy and matched; the actual Bluff JSON model with small weight perturbations generated sampled-weight evidence. Both untouched SDK ZIPs returned no evidence matches and inconclusive status because they contain no trained policy; exact supplied source exemptions were 37 UNO and 27 Bluff.

The Docker daemon was unavailable on this host. No live Docker save/build end-to-end test was performed on this host. The supplied real Dubito saved image was tested on 10 October and flagged six exact public source matches; see DUBITO_FIX.md. Container fixtures exercise the archive reader; they do not validate a particular Docker installation. Five-check medians use a warm process and exclude interpreter/dependency startup; other cases are single scans. Selected-root results do not cover arbitrary policies elsewhere in an image. No giant-image peak-memory or game-strength benchmark is claimed.

## Reproduce

Install dependencies as described in README, then:

```powershell
python -m unittest discover -s tests -v
python check_model.py stats
python check_model.py sync --manifest chroma_guard/data/catalog.json --cache reference-cache --db fresh.sqlite3 --workers 4
```

Generated tests require no network or participant models. Machine-readable measurements are in verification.json. Package installation and bundle integrity are reported separately in reports/package_verification.json beside the delivery bundle. Registry fetching, behavioral detection and automatic disqualification are outside this release.

Four added regressions cover sibling policy weights, renamed sibling source, conventional model roots despite a custom working directory, and preserved explicit-root exclusions. The actual Dubito image was checked through the CLI with the independently acquired reference, and both bugs were isolated by testing the old database with new scope and the new database with old scope. A renamed real public `rl/bot.py` also matched. The database hash stayed unchanged during checking.

## 12 October 2026: UNO repository submission intake

117 tests passed in 3.984 seconds, including 20 new URL+SHA/source-archive tests. A live public GitHub fixed-SHA check and directory/ZIP/TAR.GZ guide-shaped fixtures passed and found expected indexed code. Existing saved-image regressions still pass. Source captures were not executed or built; no changes to the public reference database occurred. Details: UNO_SUBMISSION_FORMAT.md and uno_submission_format_validation.json. Earlier timing tables remain dated measurements from their original releases.

## 12 October: model-weight responsibility

141 tests passed in 4.299 seconds. Default CLI checks now ignore copied architecture/source and compare model files only. Twenty-four focused regressions cover independent weights, changed code with copied weights, selected model paths, small and renamed numerical payloads, opaque formats, and PyTorch metadata/zero-bias false-positive controls. Focused real-image and public-checkpoint validation is in weights_only_validation.json. Earlier code-based results are retained as historical legacy-mode measurements.

## 12 October: five supplied Bluff candidates

Version 1.4.1 passed 143 tests in 4.418 seconds. Two new regressions cover extensionless/renamed HDF5 and rejection of external HDF5 links after renaming. Real lfvarela/cheat checkpoint tests cover original bytes, metadata/dataset renaming, policy-only NPZ with optimizer removal and changed-weight control. Details: BLUFF_CANDIDATE_REVIEW.md and chroma_guard/data/bluff_candidate_review.json.

The 1.4.1 cached rebuild completed all 50 pinned sources in 9.0305 seconds. Source, artifact, origin and feature rows were compared in sorted order and equal the shipped database: 50 / 5,653 / 8,211 / 90,493 respectively.

## 12 October: four supplied UNO candidates

Version 1.4.2 passed 146 tests in 4.678 seconds. The new focused tests cover a small finite linear JSON weight vector, renamed metadata/extension, NPY export, changed numerical weights and malformed/duplicate JSON controls. Nine real public-checkpoint cases verify both previously indexed linked checkpoints and the newly added CaffineDuck67 linear policy. See UNO_CANDIDATE_REVIEW.md and chroma_guard/data/uno_candidate_review.json.

The 1.4.2 cached rebuild completed all 51 pinned sources in 10.6294 seconds. Sorted source/artifact/origin/feature rows equal the shipped database: 51 / 5,654 / 8,212 / 90,493 respectively.

## 13 October 2026: Chess and LLM weights, version 1.5.0

The final source run passed **181 tests in 11.996 seconds** on Python 3.11.7. This includes all prior 146 regressions and 35 LLM cases. Coverage includes BF16 and MLX safetensors metadata, floating and quantized GGUF behavior, exact-byte and full-tensor repacking matches, sampled prefix matching across safetensors/NumPy, retained-factor rank trimming, approved-base exemptions, schema-1 migration preserving artifact/origin IDs, Chess manifests, folders/archives/saved images, metadata-looking weight filenames, bounded/invalid inputs, and independently generated same-shape controls.

The final shipped public snapshot has 237 source records from 232 repository URLs. The legacy UNO/Bluff collection remains 51 pinned records from 46 repositories. The added LLM catalog contains 190 weight-file origins representing 186 artifact identities: **8 fully indexed tensor payloads and 178 sampled tensor payloads**. Every LLM origin has a complete-file hash; hosting metadata supplies the hashes for payloads that were not completely downloaded. Eight complete payloads were independently size/hash verified. A sampled fingerprint does not prove equality of unexamined bytes. Acquisition completed without failures; all 51 legacy sources were also refreshed from their cached archives for the new numerical features.

Real-file validation uses independently downloaded public Nemotron LoRA and Qwen BF16 adapters. Seven cases passed:

| Input/control | Expected result | Warm-process seconds |
| --- | --- | ---: |
| Unchanged public adapter | `exact_bytes` | 0.058747 |
| Changed names/order/metadata | `same_tensor_values` | 0.049240 |
| Leading rank-32 factors trimmed to rank 31 | `sampled_lora_rank_overlap` | 0.048698 |
| Fresh, independently generated fixture tensors with the same framework | `no_match_in_index` | 0.048332 |
| Entirely changed harness code with copied weights | `exact_bytes` | 0.051045 |
| Saved-image fixture containing real copied weights | `exact_bytes` | 0.069661 |
| Repacked real BF16 adapter | `same_tensor_values` | 0.118834 |

The fresh control is generated tensor data, not a trained chess model or a playing-strength test. Image validation uses a Docker-save-shaped fixture; it does not exercise a live Docker daemon. Measurements are single warm-process scans excluding interpreter/dependency startup. Rank trimming coverage applies to the retained leading-factor pattern tested here, not arbitrary low-rank rotations, recompression, base merging or equivalent effective deltas.

The SQLite integrity and foreign-key checks passed. Each of the three repository lists was checked against every selected repository URL in the actual database, and relative links in the README, new guides, repository lists and archived README were verified. Detailed real-file results: [llm_verification.json](llm_verification.json). Installed-wheel and bundle verification are recorded in `reports/package_verification_v150.json` beside the downloadable bundle. The source tests can be rerun with the command above; normal checks require no reference-network access.

## GitHub source distribution

The project lives at the repository root. Historical packaging and research measurements are preserved in `docs/reports/` and `docs/research/`. Report paths have been normalized to historical fixture labels; downloaded public payloads and private submissions are not included. The generated source tests are self-contained. Run `python tools/verify_project.py` to rerun the tests, check database integrity, and check current documentation links and repository coverage.

## 14 October 2026: adversarial audit, version 1.5.1

192 automated tests passed after hardening, including 11 new security regressions. The [audit report](PENTEST.md) records 21 generated adversarial/control cases and five actual public-adapter cases. Seven prior missed-copy cases were closed by review or inconclusive results, and two malformed-input JSON failures were fixed. Six generated representation/sampling evasions remain demonstrated. The report distinguishes numerical equivalence from admission/gameplay, documents residual coverage limits, and links before/after machine-readable evidence. The frozen public database was unchanged by checks.

## 14 October 2026: updated SDK intake, version 1.5.2

202 tests passed in 8.681 seconds, including 10 new SDK/object-path/directory-path and false-positive-control regressions. Fifty independent same-shape generated adapters and a shared-zero-B/fresh-A control produced no matches. This is not a population false-positive estimate. [Updated SDK review](SDK_REVIEW_2026_10_14.md) records immutable read-only source revisions and exact approved-base identity agreement. No SDK code was run or edited.


## 14 October 2026: version 1.6.0 evidence and stress validation

242 automated tests passed in 13.366 seconds. New controls cover numerical
normalization/reshape/transpose, reciprocal LoRA scaling, paired permutations,
invertible rotations, ranks 1/4/64/128 for comparison, independent real gradient
training, local/private comparisons, evidence output preservation, provenance
hashing, explicit online metadata/full verification/privacy/failure behavior,
repository capture with added comparisons and malformed image manifest scope.
Saved-image SDK metadata is read without treating it as trained weights;
misleading metadata filenames cannot exempt binary model payloads.

Database integrity/foreign keys, coverage counts and guide/repository links passed.
The index remains 237 source records / 232 repository URLs / 577 weight artifact
identities; 26 artifacts have new numeric identities and four have bounded LoRA
product samples. These advanced counts are subsets, not additional model counts.
The LLM corpus remains eight full and 178 sampled artifact identities.

The two-seed [stress test](STRESS_TESTING.md) covers 2,736 cases, including 1,230
independent training probes: 1,200 ordinary different-seed probes did not match,
while six deterministic and 24 convergent independent runs did match. All matches
remain neutral human-review evidence. 724 ordinary copy transforms were found;
two targeted sampled-prefix attacks and the separate real crop-plus-edit case
remain misses. No zero-FP claim or population detection-rate estimate is made.

Current [verification](reports/verification_v160.json),
[aggregate stress observations](reports/stress_summary_v160.json),
[real adapter audit](reports/pentest_real_v160.json),
[performance medians](reports/performance_v160.json) and
[live bounded acquisition](reports/online_full_v160.json) document scope and limits.
