> Historical version 1.4.2 documentation. For current behavior, use the [overall README](../README.md) and the game guides.

# CHROMA Guard: UNO and Bluff reuse evidence checker

Give this checker a saved Docker image (.tar), model file, source ZIP/TAR, or captured source directory. Local checks are offline; the explicit `check-repo` command additionally accepts a public GitHub URL plus a full commit SHA. By default it returns JSON evidence about indexed **model weights only**. Source-code reuse does not trigger the default result. It never executes a submitted agent, imports participant modules, unpickles checkpoints, or contacts a model service. `check-repo` downloads a fixed public source archive; other checks never fetch repositories. A match requires organizer review; it does not establish plagiarism.

## Install and run

Requires Python 3.10+ (tested with 3.11.7). Open a terminal in this folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install .
.venv\Scripts\python.exe check_model.py "C:\submissions\uno-team.tar" --game uno
.venv\Scripts\python.exe check_model.py "C:\submissions\bluff-team.tar" --game bluff
```

After installation, `chroma-guard check FILE --game uno` and `python -m chroma_guard check FILE --game uno` also work. The database ships with the package; no initial download is required. Dependencies are NumPy, h5py, ONNX and MessagePack. PyTorch and TensorFlow are unnecessary. Install dependencies before taking the inspector offline. `--game` is mandatory because identical artifacts can belong to different games. Filename shorthand is equivalent to `check`.

## Agent integration

Use an argument array, capture stdout, parse one JSON object, and retain the process exit code:

```python
import json, subprocess, sys
from pathlib import Path

checker = Path("check_model.py").resolve()
result = subprocess.run(
    [sys.executable, str(checker), str(Path(filename).resolve()),
     "--game", "uno"],
    capture_output=True, text=True, timeout=120,
)
report = json.loads(result.stdout)
print(report["status"], report.get("match_count", 0))
```

`filename` is the submitted saved-image TAR, model file or directory. Default repository/directory/archive checks select `weights/`, `models/`, `checkpoints/` and paths declared in submission.json models; unrelated source/services are not compared. Set the game per submission; append `--foss-only` if your comparison policy excludes public references with unverified licenses. Choose an organizer timeout appropriate to its size. Keep this process separate from the game's stdin/stdout protocol.

| Exit | Status | Meaning |
| --- | --- | --- |
| 0 | `no_match_in_index` | No evidence found against selected indexed references. Does not prove originality. |
| 10 | `review_required` | Evidence exists; inspect matches, provenance and permitted reuse. |
| 20 | `inconclusive` | Unsupported/incomplete inspection, no meaningful policy content, or no references for the game. |
| 2 | `error` | Missing input/database, invalid scope, resource limit or rejected input. Argument syntax errors use normal argparse stderr. |

Checks include `plagiarism_verdict: null`, scope, coverage, warnings, elapsed time and matches. Matches give submitted path, reference SHA-256, method, evidence and source origins. Paths inside ZIPs use `!`. `--limit 100` bounds returned matches and reports truncation; it does not stop searching early. Exact supplied SDK source is reported in `exempt_sdk_source`; edited starter source is inspected.

## Comparison methods

| Method | Coverage and limits |
| --- | --- |
| `exact_bytes` | SHA-256 of files/ZIP members; payloads at least 256 bytes. Survives filename changes. |
| `same_tensor_values` | Full numeric dtype, shape and payload multiset, ignoring names/order/metadata. Safetensors, numeric NPY/NPZ and plain numeric CSV matrices, HDF5 datasets, ONNX top-level initializers and numeric Flax MessagePack arrays/scalars and the published Cheat two-head MLP JSON schema. |
| `same_pytorch_storage` | Same multiset of ZIP checkpoint storage buffers at least 512 bytes. Metadata is not unpickled; shape/architecture equivalence is not established. |
| `shared_tensor`, `shared_storage` | Informative shared tensors or at least two large storage buffers; shared initialization/bases can explain matches. |
| `source_similarity` | Identifier-normalized token shingles/winnowing: at least 15 shared fingerprints, 80% containment in the smaller file. Python/notebook code and heuristic C/C++/Java/JS/TS/Rust/Go lexer. Common APIs/boilerplate can match. |
| `sampled_weight_similarity` | Up to 512 deterministic values per informative float tensor. Names/shapes/dtypes match, relative L2 ≤ 0.01, cosine ≥ 0.999. Unsampled changes can escape. |
| `shared_binary_blocks` | At least three aligned non-low-entropy 64 KiB blocks. Insertions/repacking can defeat this fallback. |

Legacy pickle-based PyTorch, joblib, pickle, `.keras`, `.pb` and opaque formats receive exact/block inspection where possible. Modern PyTorch ZIP storage inspection also works without an extension. This release does **not** recover numerical tensors from PyTorch pickle metadata; near-weight matching is unavailable there. BF16/quantized safetensors, external ONNX/HDF5 data and unsupported/chunked Flax MessagePack extensions are unsupported. MessagePack is decoded with a bounded numeric-only reader without importing Flax/JAX or loading objects. Unsupported, malformed and LFS-pointer payloads generate warnings and can make no-match results inconclusive. Missing dependencies reduce coverage.

Plain numeric CSV is normalized as a float64 matrix, with no header/state labels, formulas or comments. It is capped at 16 MiB and four million values; nonfinite values and irregular rows are rejected. JSON numerical support is limited to the `play`/`accuse` MLP schema with validated dimensions, flattened weight counts and finite numbers, capped at 16 MiB. Other JSON remains opaque metadata. Formatting/generation changes do not conceal those supported numerical payloads. Numeric files and source matching do not prove ML use. Shared architecture alone is not evidence. Distillation, heavy retraining, tensor permutation, quantization and behavior copying can escape these methods. Behavioral evaluation is a documented future extension, not implemented detection.

## Database and model list

The curated snapshot contains **51 pinned source records from 46 repositories, 392 checkpoint paths / 391 distinct checkpoint payloads, and 239 ML source paths**. Many checkpoints are consecutive snapshots of one model, not independent model families. The new UNO CSV and pickle Q-tables are two serializations of one policy. The 5,654 indexed artifacts include internal storage/metadata and must not be called 5,652 models. Historical revisions produce additional source records without being additional repositories.

**Thirteen repositories (including source-only implementations) and 23 checkpoint payloads have repository-backed FOSS license evidence** (MIT or Apache-2.0): six UNO, seventeen Bluff. The other 366 distinct checkpoints are publicly accessible with unverified licenses and categorized separately. Default checks search both categories for evidence; `--foss-only` restricts comparisons to FOSS. Public accessibility does not grant reuse permission. Repository licenses were verified; separate weight licenses were not established.

The organizer’s updated target is publicly discoverable, prominent UNO/Bluff references; a verified license is optional metadata. Relevant prominent results were checked and missing published policies/learning implementations added. [The dated search audit](../chroma_guard/data/prominence_audit.json) records results, coverage and exclusions. Search rankings vary; this is an audited snapshot, **not every available model**. GitHub and Hugging Face were searched; no verified relevant UNO/Bluff gameplay policy from Hugging Face was selected. Dice bluffing, poker, LLMs, unrelated UNO vision/diffusion projects, pure scaffolds and empty learning stubs were excluded. Additional bounded GitLab and Codeberg metadata queries are recorded, but their results were not all individually inspected. Zenodo queries failed and do not establish coverage there. An apparent Hugging Face UNO-RL repository was pinned and inspected; it contained no model payload. Some downloads failed/were too large. Public variants have not been proven compatible with organizer SDK rules.

- [Human-readable source list and coverage](CORPUS.md)
- [Prominent search-result coverage audit](../chroma_guard/data/prominence_audit.json)
- `chroma_guard/data/artifacts.csv`: every selected path, revision, role, size, hash, license category and direct source URL.
- `chroma_guard/data/catalog.json`: pinned acquisition manifest, license basis, exclusions and warnings.
- `chroma_guard/data/coverage.json`: machine-readable counts.
- `chroma_guard/data/references.sqlite3`: prebuilt index of fingerprints and limited numerical samples, not redistributed full model weights.

```powershell
python check_model.py stats
python check_model.py catalog --game bluff --foss-only
```

Checks open SQLite read-only. Hash/tensor-shape/feature indexes retrieve candidates without loading all reference weights. SHA deduplication preserves source/path aliases.

## Cross-team comparison

Copy the shipped index to a private organizer database and add immutable captures:

```powershell
Copy-Item chroma_guard/data/references.sqlite3 private.sqlite3
python check_model.py add "C:\captured\team-a-v1.tar" --game uno --id team-a-v1 --label "Team A version 1" --category participant --db private.sqlite3
python check_model.py "C:\captured\team-a-v1.tar" --game uno --exclude-source team-a-v1 --db private.sqlite3
```

Check before adding to avoid self-matches. `--exclude-source` excludes one ID; exclude all earlier versions of the same team with organizer logic or a fresh comparison database. Saved-image additions index visible selected files using the same layer merge; add and check accept the same `--image-root` options. Retain the returned archive hash and inspection scope. Repeated adds retain earlier origins; use a new ID per immutable version. Verify licenses before marking local additions FOSS. Keep participant data private.

## Discovery and reproducible rebuild

These commands are explicitly online; normal checks never fetch anything:

```powershell
python check_model.py discover --output candidates.json
python check_model.py sync --manifest chroma_guard/data/catalog.json --cache reference-cache --db rebuilt.sqlite3 --workers 4
```

Discovery searches GitHub/Hugging Face with finite caps and saves candidates for manual relevance/license review. GitHub may rate-limit; optional `GITHUB_TOKEN` is read from the environment without printing. Discovery never adds candidates automatically. To extend the manifest, preserve schema version 1 and provide source ID/game/license/category, a pinned HTTPS archive SHA-256 and selected asset paths/hashes; the supplied catalog is the example.

`sync` verifies every hash, uses 1–8 download workers, caches downloads and returns partial failures explicitly. Download cap is 128 MiB with approved public hosts; Hugging Face CDN redirects currently require separate vetted ingestion. Changed pinned artifacts fail closed.

## SDK integration

[SDK review and integration plan](SDK_REVIEW_AND_PLAN.md) covers all three SDKs, identities and rulebook differences. Originals were untouched; no SDK commits were made.

- UNO: the updated 12 October submission guide specifies **repository URL plus full 40-character commit SHA**. Use `check-repo` for public GitHub intake, or inspect the organizer-captured checkout/source ZIP/TAR. Saved-image checking remains available after the pipeline build.
- Bluff: saved Docker image TAR intake remains supported. Pass the TAR directly. The checker merges image layers, respects file replacements and whiteouts, and scans selected final files before runtime. It records the archive SHA-256 and recognizes selected submission manifests. Organizer admission validation is separate.
- Original SDK documentation describes UNO repo/commit builds and Bluff registry image digests; those original contracts are recorded in the SDK plan. Registry downloading and gameplay execution remain organizer tasks.
- Chess: outside the corpus. Recognized `chess.*` manifests are rejected. Shared approved Chess bases are expected.

## Saved Docker images

```powershell
python check_model.py "C:\submissions\team.tar" --game uno
python check_model.py "C:\submissions\team.tar" --game bluff --foss-only
python check_model.py "C:\submissions\team.tar" --game uno --image-root /app --image-root /opt/models
```

Default inspection includes the image's non-root `WorkingDir` **and** `/app`, `/models` and `/weights`. Existing roots are resolved and deduplicated, so an SDK launcher in `/app/sdk` does not hide a sibling project in `/app/project`. Explicit `--image-root` values replace those defaults. Confirm that these paths include the submitted source and weights. Use `--image-root /` to inspect all final files within resource limits. Reports state selected roots and the number of uninspected regular files; a scoped no-match does not cover other paths. SDK exact-source exemptions apply inside images as well.

Supports single-image Docker-save TARs, single-platform OCI archives, gzip outer archives and plain/gzip layers. Multi-image saves, ambiguous multi-platform indexes and OCI zstd layers are rejected. OCI descriptor SHA-256 and size are validated. Docker archive SHA-256 identifies the bytes received; it does not independently establish a claimed registry identity. Flat filesystem exports are readable but warn that image configuration/identity is absent. Files deleted by later layers do not count as submitted final models. Links resolve only within the image and never read host files. No Docker daemon, image build, extraction or container execution is required.

Format references: [Docker image save](https://docs.docker.com/reference/cli/docker/image/save/) and [OCI filesystem layers](https://github.com/opencontainers/image-spec/blob/main/layer.md). Dockerfile inputs remain available with `--context DIR`; these inspect local build inputs without running build steps and cannot verify final image contents.

## Limits and tests

Limits: 512 MiB/file, 1 GiB cumulative input plus expanded members, 5,000 artifacts, three ZIP levels and 2 MiB/source. These are below UNO's 2 GiB compressed upload allowance. Large submissions need organizer-managed bounded batches; separate batches can miss cross-file evidence. Memory scales with payload and temporary numeric arrays; this is not streaming inspection. Saved-image limits additionally cap the outer archive at 8 GiB, declared expanded layer payloads at 16 GiB, metadata at 100,000 entries and layers at 256. Selected final payloads use the file/cumulative limits above. Directory/ZIP symlinks, unsafe archive paths, encrypted/duplicate members and excessive expansion are rejected or reported incomplete. Image links use bounded internal resolution. Use a disposable resource-limited inspector process: malformed native-parser inputs remain a dependency risk despite non-executing model inspection.

```powershell
python -m unittest discover -s tests -v
```

**146 tests pass**, covering malicious pickle non-execution, archive attacks, reserialization, near weights, unrelated weights, scope filters, SDK exemptions, MessagePack/CSV/JSON parsing, Go policy renaming, saved-image merging/whiteouts/links, cross-team image indexing and JSON/exit contracts. All 51 pinned sources rebuilt to equivalent logical database rows. Docker/OCI fixtures include real checkpoint bytes; the separate capability study also built and ran the organizer-authorized generated test images. Real checkpoint checks and measured timings: [verification report](TESTING.md), `docs/verification.json`.

RLCard references include UNO-compatible DQN/NFSP training source, with no pretrained UNO checkpoint in the inspected model zoo. Its published poker weights were excluded. Matches to common learning framework code require checking permitted library reuse; they do not imply copied trained weights.

## Version 1.2.2: real submission correction

The organizer-supplied Dubito image exposed a missing public reference and a default scope bug: version 1.2.1 scanned only the SDK working directory and missed sibling application code. This release includes independently downloaded, pinned isBre/Dubito learning source and fixes the default roots. The same unmodified image now produces `review_required` with six SHA-256 source matches to GitHub, including `rl/bot.py` and `rl/train.py`; renamed identifiers also produce source-similarity evidence. These are public code matches, not proof of trained-weight copying. The 47.8 MB training-data CSV is not counted as a reference checkpoint and its numeric-inspection warning remains. [Real-image validation](DUBITO_FIX.md) documents both isolated failures and the fix. The corpus is a curated snapshot and can still miss publicly available projects.

## Practical copy-and-containerize references

The organizer’s priority is finished public agents and already-trained ML files that participants can reuse with little effort. [Ready-to-reuse inventory](READY_TO_REUSE.md) separates the 17 repositories with indexed checkpoint files from source-only learning projects. Two of those repositories also have Docker recipes in the inspected archives: dheeren-tejani/uno_bot and psnfiller/cheat. The published checkpoints and relevant learning source are already indexed. Docker recipes are recorded as packaging metadata, not standalone plagiarism evidence. A recipe, checkpoint and loading-code candidate do not prove that the public project works unchanged in the organizer SDK. No participant training is needed to copy published checkpoint bytes, but dependencies and protocol adaptation may still be required. Machine-readable inventory: `chroma_guard/data/reuse_readiness.json`.

## UNO URL + commit SHA intake (version 1.3.0)

Read against the updated `UNOsubmission.md` on 12 October 2026. [Format compatibility and commands](UNO_SUBMISSION_FORMAT.md) covers public URL + full SHA, captured source directories, source ZIPs and source TARs. `check-repo` verifies that GitHub resolves the exact requested commit and records the downloaded archive hash. A branch or abbreviated SHA is rejected. It never clones into or changes the participant repository, builds Docker, imports their code or runs gameplay.

```powershell
python check_model.py check-repo https://github.com/TEAM/uno-agent --commit FULL_40_CHARACTER_SHA --game uno
python check_model.py "C:\captured\uno-checkout" --game uno
python check_model.py "C:\captured\uno-source.tar.gz" --game uno
```

Private repositories require an organizer-captured directory/ZIP/TAR using its normal authentication; this command does not consume credentials. `.git` metadata is ignored in captured directories and recognized source TARs. Local source inspection does not verify checkout HEAD/clean status; the organizer must capture the requested revision as the guide specifies. LFS pointers, missing submodule content and unsupported models remain incomplete evidence. The checker’s current 512 MiB remote/ZIP/per-file and 1 GiB expanded-input bounds are below the guide’s 2 GiB compressed-upload allowance. Manifest admission, ownership, deadlines/freeze, Docker build, protocol and GPU/VRAM validation remain separate pipeline tasks.

## Version 1.4.0: weights-only default

The organizer clarified that this service checks copied model weights; code, other services, dependency/admission checks and runtime validation are handled elsewhere. Default `check` and `check-repo` compare **model weights only**. Fresh weights remain unflagged even when architecture code comes from GitHub or a framework. Known copied weights still match when filenames, metadata, archive packaging or caller code change.

Repository inputs inspect model folders (`weights/`, `models/`, `checkpoints/`) and manifest-declared model-file paths. A direct model filename or direct model-folder path is also supported. Source files alone cannot yield a weight match; missing/unsupported/opaque weights are inconclusive. PyTorch ZIP inspection excludes data.pkl metadata and low-entropy initialization buffers from partial matches while retaining complete storage-multiset comparison. Large opaque model formats retain the documented coverage limits.

```powershell
python check_model.py check-repo https://github.com/TEAM/uno-agent --commit FULL_40_CHARACTER_SHA --game uno
python check_model.py C:\captured\uno-agent --game uno
python check_model.py C:\captured\uno-agent\weights --game uno
```

A no-match result covers the selected model files and current index; it does not establish originality. `--include-code` is retained only as an explicit legacy comparison option. For Python API callers, request the focused mode with `Database.check(path, game, weights_only=True)`; the existing library default retains compatibility. Admission/protocol/ownership/Dockerfile correctness and gameplay are not weight findings. [Weight-focused validation](WEIGHTS_ONLY.md) records the revised test results.

## Version 1.4.1: organizer-supplied Bluff candidate review

Added the extensionless published Keras checkpoint from `lfvarela/cheat`, independently acquired at a pinned GitHub commit. HDF5 magic recognition now supports missing or changed filename extensions while retaining external-link/data and resource checks. Real-copy validation detects the exact file, renamed/repacked HDF5 and policy-only NPZ with optimizer state removed; changed numerical weights produce no match. [Five-repository audit](BLUFF_CANDIDATE_REVIEW.md) explains ML evidence, reuse effort, database membership and remaining limits, including source-embedded logistic-regression coefficients.

## Version 1.4.2: four supplied UNO candidates

The linked `dav0dea/uno-bot/example_model.h5` and `dsbarik/UNO-RL-Project-/uno_agent.pth` files were already indexed; their current public hashes and detection were verified. Added `CaffineDuck67/uno-ai-research/results/learned_weights.json`: ten learned linear-policy parameters from Monte-Carlo self-play. Bounded JSON weights/features parsing supports exact bytes, changed metadata/extension and float64 NPY exports. Camera classifiers in `alexcoder04/uno-player-final` are documented as outside the gameplay-policy corpus. See [UNO audit](UNO_CANDIDATE_REVIEW.md).
