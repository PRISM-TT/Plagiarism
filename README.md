# CHROMA Guard — model-weight copying checker

Version **1.5.2**. Check a saved Docker image, model/adapter file, captured submission folder or source archive and receive JSON evidence about copied **weights**. UNO, Bluff, Chess and generic LLM/LoRA inputs are supported. Local checks work offline and never execute submitted code, unpickle a model, launch Docker or query a model service. `plagiarism_verdict` is always `null`: the organizer reviews evidence.

## Guides and actual database lists

| Game | Detailed detection, formats, responses and limits | Linked repositories from the shipped database |
| --- | --- | --- |
| UNO | [UNO guide](docs/UNO.md) | [UNO repositories](docs/UNO_REPOSITORIES.md) |
| Bluff | [Bluff guide](docs/BLUFF.md) | [Bluff repositories](docs/BLUFF_REPOSITORIES.md) |
| Chess / LLM | [Chess and LLM guide](docs/CHESS.md) | [Chess / LLM repositories](docs/CHESS_REPOSITORIES.md) |

## Install and call it

Python 3.10+ is required; tested with Python 3.11.7. Dependencies are NumPy, h5py, ONNX and MessagePack. Install them before moving the inspector offline. PyTorch, TensorFlow, PEFT and a GPU are not required to inspect weights.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install .
.venv\Scripts\python.exe check_model.py "C:\submissions\uno-team.tar" --game uno
.venv\Scripts\python.exe check_model.py "C:\submissions\bluff-team.tar" --game bluff
.venv\Scripts\python.exe check_model.py "C:\submissions\chess-team.tar" --game chess
.venv\Scripts\python.exe check_model.py "C:\submissions\adapter_model.safetensors" --game llm
```

Installed entry points also work: `chroma-guard check FILE --game chess` or `python -m chroma_guard FILE --game chess`. The package includes its prebuilt SQLite index; no initial model download is required. Ordinary checks never fetch references. The game is mandatory; public LLM references are shared across games, while private game-specific entries remain scoped.

## Pipeline

1. Identify a direct file, folder, source archive or saved image. For images, reconstruct selected final filesystem paths including layer replacements/deletions, without extraction or execution.
2. Select weight/model/checkpoint/adapter folders, recognized model-file extensions and supported manifest-declared paths. Ignore ordinary source and known LLM metadata.
3. Compute file hashes and supported numeric fingerprints. Stream large local safetensors/GGUF rather than allocating their entire payload. Recognize exact approved chess base hashes separately from trained adapters.
4. Use SQLite hash, tensor, shape and inverted-feature indexes to find relevant references. Compare full tensors where available and report sampled evidence separately.
5. Return one JSON object, scope, coverage, warnings, source links and an exit code. Never turn a match into an automatic plagiarism verdict.

## Results

| Exit | Status | Meaning |
| --- | --- | --- |
| 0 | `no_match_in_index` | No evidence in the selected index; does not prove originality. |
| 10 | `review_required` | One or more weight matches need review. |
| 20 | `inconclusive` | Absent, unsupported or incomplete weights, or empty reference scope. |
| 2 | `error` | Rejected input, resource/scope error or processing failure. |

The per-game guides explain the complete response fields and contain an agent integration example. Parse stdout as JSON and keep the exit code. `--limit 100` bounds returned evidence, not the search; several methods/aliases may match one model. `--include-code` opts into legacy code-and-weight inspection. Source matches then have a different meaning from trained-weight matches.

## Comparison features

| Method | Evidence |
| --- | --- |
| `exact_bytes` | Same complete-file SHA-256; survives filename/code changes. |
| `same_tensor_values` | Same multiset of full dtype/shape/values; names/order/ordinary metadata ignored. |
| `same_pytorch_storage` | Same informative raw storage multiset from ZIP checkpoints, without unpickling. |
| `shared_tensor`, `shared_storage` | Partial exact numeric/storage overlap; shared bases/initialization may explain it. |
| `sampled_weight_similarity` | Full-index references: deterministic float samples, relative L2 ≤ 0.01 and cosine ≥ 0.999, with matching names/shapes/dtypes. |
| `sampled_tensor_similarity_ignoring_names` | At least two and at most 128 informative tensors, one-to-one pairing by shape/dtype, each within 1% relative L2 and cosine ≥ 0.999. Full-reference sampled evidence; names ignored. |
| `sampled_llm_tensor_overlap` | At least four informative numeric prefixes and 95% reference-sample agreement; names ignored. Remaining bytes are unverified. |
| `sampled_lora_rank_overlap` | Retained small-rank factor samples; tested on rank-32-to-31 leading-factor trimming. Does not establish full/effective-delta equality. |
| `shared_binary_blocks` | At least three informative aligned 64 KiB blocks in supported opaque fallback paths. |

Supported numeric readers include BF16/F16/F32/F64 safetensors, floating-point GGUF, NumPy, HDF5, ONNX, supported numeric MessagePack and documented game-specific JSON/CSV schemas. Quantized GGUF currently has exact-byte comparison only. Architecture/framework/config reuse alone is not default weight evidence. Transposition, factor rotation, arbitrary recompression, quantization, distillation, heavy retraining, base merging and behavioral imitation can escape these methods.

The new streaming and LLM sampled methods apply to default weight-only inspection. `--include-code` is the legacy comparison path with narrower numerical coverage; use the default for the LLM service. Format references: [safetensors format](https://github.com/huggingface/safetensors/blob/main/README.md) and [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md).

## What is in the database

The original UNO/Bluff snapshot contains **51 pinned source records from 46 repositories**, 392 selected checkpoint paths representing 391 distinct checkpoint payloads, plus legacy ML source references. Source-only records are not claimed as default weight coverage.

The new LLM acquisition catalog contains **190 weight-file origins**, including an additional GGUF representation of the same small Nemotron adapter. The current LLM database contains **186 distinct artifact identities: 8 full-tensor, 178 sampled-tensor and 0 exact-only**. Whole-file hashes for non-downloaded public references are hosting metadata; complete locally downloaded subset hashes are independently verified. Sampled references are not presented as full tensor equality. Machine-readable final coverage: [llm_coverage.json](chroma_guard/data/llm_coverage.json).

Most chess-related references are on other bases, are task-specific, or have limited model-card provenance. **141 Gemma3 entries are experiment/checkpoint variants from one publisher.** They are not 141 independent strong chess engines. Source/base categories and role notes are preserved in [llm_catalog.json](chroma_guard/data/llm_catalog.json).

The public LLM snapshot is categorized `public_llm_reference`, with licenses unverified for this delivery. Default checks include public references. `--foss-only` excludes those records and uses only explicitly classified FOSS sources; it is not the right option if you want all public LLM copying references. Public accessibility does not grant reuse permission.

## Approved frozen chess bases

| Label | Repository | Exact filename |
| --- | --- | --- |
| horizon | [NANI-Nithin/K2-Horizon-3.7B-GGUF](https://huggingface.co/NANI-Nithin/K2-Horizon-3.7B-GGUF) | `K2-Horizon-3.7B-Q4_K_M.gguf` |
| qwen | [empero-ai/Qwen3.8-4B-Distill-GGUF](https://huggingface.co/empero-ai/Qwen3.8-4B-Distill-GGUF) | `Qwen3.8-4B-Q4_K_M.gguf` |
| nemotron | [lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF](https://huggingface.co/lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF) | `NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf` |
| gemma | [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) | `gemma-4-E4B-it-Q4_K_M.gguf` |

Only the recorded complete-file hashes are exempted. An adapter's claim to use a base is not a verified match to the organizer's frozen bytes. Approved-base-only input is inconclusive for adapter copying. Chess rules/gateway admission are separate, including the current rank range 1–32 and the still-pending official tensor/dtype/byte specification and external-adapter reuse policy.

## Add private references and rebuild public indexes

```powershell
Copy-Item chroma_guard/data/references.sqlite3 private.sqlite3
python check_model.py add "C:\captured\team-a" --game chess --id team-a-v1 --label "Team A v1" --db private.sqlite3
python check_model.py "C:\captured\team-b" --game chess --db private.sqlite3
python check_model.py stats --game chess
python check_model.py catalog --game uno
```

Check before adding to avoid self-matches. Use `--exclude-source ID` for one immutable version and organizer logic for multi-version team exclusions. Keep participant captures private. SQLite checks are read-only. Database version 1 remains readable; opening a writable database upgrades the source game scope to version 2 while preserving existing artifact/origin IDs.

These commands are explicitly online:

```powershell
python check_model.py check-repo https://github.com/TEAM/agent --commit FULL_40_CHARACTER_SHA --game chess
python check_model.py sync --manifest chroma_guard/data/catalog.json --cache reference-cache --db rebuilt.sqlite3
python check_model.py sync-llm --manifest chroma_guard/data/llm_catalog.json --cache llm-reference-cache --db rebuilt.sqlite3 --workers 4
```

`check-repo` captures a fixed public GitHub source archive and validates its commit identity. It never changes the repository, fetches LFS payloads, builds Docker or runs code. Public index syncs use pinned acquisition metadata; failures are explicit. `sync-llm --exact-only` imports available curated whole-file hashes without downloads, with weaker repacking coverage. Full payload downloads validate size and SHA-256; sampled acquisition validates bounded headers/ranges and caches fingerprints. A hashless future Git reference requires a pinned Git blob identity and is sampled only. Failed enhancement leaves an available exact-hash reference, without claiming enhanced coverage.

## Scope, resource bounds and tests

Direct safetensors/GGUF: 8 GiB/file, 16 GiB cumulative, bounded tensor/header counts and 4 MiB processing chunks. Other direct formats: 512 MiB/file. Source ZIP/TAR/image selected members: 512 MiB; their original archive limits still apply (including 8 GiB outer saved image, 16 GiB declared layer expansion and 100,000 image metadata entries). Do not interpret these as organizer upload allowances. Container link resolution never reads host paths; source/archive symlinks and unsafe paths are rejected.

Admission, Git ownership/freeze, dependencies, SDK behavior, evidence requests, engine provenance, GPU/VRAM, clocks, gameplay and behavioral plagiarism are not validated by this service. The Chess SDK and downloaded UNO/Bluff originals remain read-only; no commits or SDK edits were made.

```powershell
python -m unittest discover -s tests -v
```

**202 automated tests passed**, including SDK intake and false-positive regression controls. See [testing report](docs/TESTING.md) and [LLM real-file validation](docs/llm_verification.json) for final measured tests, copy controls, runtime and coverage. Public weights are not bundled; the package contains fingerprints, samples and provenance.

## Research and release evidence

- [Extensive Chess adapter research](docs/research/CHESS_ADAPTER_RESEARCH.txt) and [browsable catalog](docs/research/CHESS_ADAPTER_CATALOG.html), with [machine-readable inventory](docs/research/chess_adapter_research.json). These are dated research snapshots; the live copying index is described above.
- [Repository reuse categorization](docs/research/REPOSITORY_REUSE_CATALOG.md), retained as a historical assessment. Use the game-specific database lists for current scope.
- [Installed-package validation](docs/reports/package_verification_v150.json) and [documentation validation](docs/reports/documentation_verification_v150.json). Historical local fixture paths are normalized in published reports.

Run `python tools/verify_project.py` after installing the project to verify tests, database integrity and current guide links. Rebuild commands above acquire public references explicitly; cached archives, full third-party weights, SDK checkouts and participant submissions are not part of this repository.

## Security audit and hardening (1.5.1)

Read the [adversarial audit](docs/PENTEST.md) before interpreting a no-match result. The audit reproduces 21 generated cases and five real public-adapter cases. Seven missed-copy cases were closed by detection or an inconclusive result, and two malformed-input JSON failures were fixed. Six representation/sampling evasions remain demonstrated.

Default saved-image checks now discover recognizable model-file extensions throughout the final image as well as application roots. Explicit `--image-root` settings remain restrictive. The response lists additional paths in `docker_context.out_of_root_model_files_inspected`. Arbitrary renamed/encoded data outside selected paths can still escape static selection. Directory discovery is capped at 100,000 entries.

`sampled_tensor_similarity_ignoring_names` pairs at least two and at most 128 informative tensor sketches one-to-one using matching shapes/dtypes and the existing per-pair 1% relative-L2 / 0.999-cosine thresholds. It helps with tiny perturbations plus tensor renaming for full references, but does not repair the 178 sampled-only references or establish full equality.

`coverage.originality_established` is always `false`; `coverage.known_evasion_limits` summarizes remaining limitations. `tensor_inspection_complete` means the selected format could be parsed, not that all runtime weights were found or originality established. Handle exit 2/error and exit 20/inconclusive as failed or pending review, and keep organizer-controlled game, database, exclusions, roots and license filters outside participant control.

## Updated SDK contracts (14 October 2026)

The [read-only SDK review](docs/SDK_REVIEW_2026_10_14.md) records exact revisions, current submission forms, anti-evasion recommendations and false-positive handling. UNO/Bluff now document immutable image-digest intake; the inspector checks an organizer-captured local image export. Chess supports ranks 1–32, captures an adapter directory and serves it separately from the harness. Official adapter registry/training-checkpoint compatibility and external-adapter reuse policy remain pending. Algorithms and null adapters must not receive plagiarism accusations merely for lacking weights.
