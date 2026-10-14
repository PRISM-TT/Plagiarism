# UNO — weight-copy detection guide

Version 1.6.0. This service checks model weights. A positive result requires review; no-match does not prove originality.

[Overall README](../README.md) · [Database repository list](UNO_REPOSITORIES.md)

## Run it

```powershell
python check_model.py "C:\submissions\uno-team.tar" --game uno
python check_model.py "C:\captured\team-folder" --game uno
python check_model.py "C:\captured\adapter_model.safetensors" --game uno
```

```powershell
python check_model.py check-repo https://github.com/TEAM/agent --commit FULL_40_CHARACTER_SHA --game uno
```

`check-repo` is explicitly online and read-only. Local file/folder/image checks are offline. It does not materialize Git LFS or build/run the repository.

## UNO-specific detection

The game-specific corpus contains published UNO Q-tables and learned policy checkpoints. Weight matches concern the actual numeric policy; using the same environment, action encoding, SDK, architecture or training framework is not a weight match.

- `dav0dea/uno-bot`: its published HDF5 `example_model.h5` is a weight reference. Renaming datasets or changing HDF5 metadata can still match the same arrays.
- `dsbarik/UNO-RL-Project-`: `uno_agent.pth` is inspected as a PyTorch ZIP checkpoint. The inspector compares raw informative storage without loading pickle. This is narrower than reconstructing named neural tensors.
- `CaffineDuck67/uno-ai-research`: the learned linear JSON vector has finite weights and feature names. Formatting and feature-label metadata changes do not conceal the numeric vector; exporting the same float64 vector to NPY can still match. Malformed/nonfinite vectors and duplicate JSON keys are not accepted as complete numeric inspection.
- Numeric CSV Q-tables are parsed as rectangular float64 matrices without headers, formulas or comments. The CSV/NumPy methods compare numerical arrays; they do not interpret arbitrary Python state-key strings or prove the policy is a legal UNO agent.

Known UNO sources without trained checkpoints remain useful in the optional legacy code index but do not trigger default weight checks. The source-only entries are clearly marked in the repository list. The shared LLM index is also searched for UNO, so a copied public LLM adapter is not missed merely because it was published for chess or general use. A match does not prove that such an adapter is permitted or suitable for UNO.

The updated public URL + full commit workflow is supported through `check-repo`. It downloads a pinned source archive and records its identity; it does not build Docker or verify model inference. Git LFS pointers are not weights: supply an organizer-captured checkout with actual LFS payloads. Source-only `.tar`/ZIP captures and final saved images have different inspection scopes; the response tells you which was used.

## What gets scanned

- A direct model/adapter file is accepted, including a renamed supported tensor file.
- Directories select `weights/`, `models/`, `checkpoints/`, `adapters/`, `adapter/`, `lora/` and `lora_adapter/`, recognized model-file extensions, and manifest-declared weight paths. Ordinary launcher/source code is not compared by default.
- Recognized `submission.json` manifests can declare `models` as relative file paths or objects containing a string `path`. The current Chess manifest declares an `adapter` directory or null; the checker selects `adapter_model.safetensors` inside it. Legacy `adapter_path` and direct-file conveniences are also understood, but are not the official Chess admission format. Missing declared files prevent a clean no-match; unsafe paths are rejected.
- Source ZIPs and recognized SDK source TARs scan selected weight members without extracting or executing submitted code. A single wrapper folder is recognized for supported source manifests.
- Saved Docker/OCI images are inspected as a final filesystem: later layers replace earlier files and whiteouts remove deleted files. Selected roots include a non-root image `WorkingDir`, `/app`, `/models` and `/weights`. `--image-root` overrides them. Image selection uses recognized weight paths/names; do not assume an arbitrary custom path is covered. Use an explicit containing root and inspect `weight_scope`/`docker_context`.
- Ordinary Git metadata and source files do not become weight evidence. Recognizable models inside `.git` are still compared. Well-formed textual LLM metadata is ignored; unrecognized binary data disguised as metadata remains incomplete evidence. A source-only or metadata-only submission is generally `inconclusive`.

Direct local safetensors/GGUF files stream with an 8 GiB per-file and 16 GiB cumulative bound, rather than loading each complete file into memory. Other direct formats retain a 512 MiB per-file cap. ZIP/TAR/image selected members retain a 512 MiB cap and their bounded archive expansion limits; they are not a route for scanning an arbitrary 8 GiB model inside an image. This is an inspector resource limit, independent of an organizer's upload allowance.

Supported numeric comparisons include F16/F32/F64 and BF16 safetensors, floating-point GGUF, numeric NumPy, HDF5, ONNX initializers and tensor constants, including nested graphs and functions, supported numeric MessagePack and the documented game JSON/CSV policies. BF16 is hashed in its stored representation and decoded only for bounded numerical samples. Unsupported formats and quantized GGUF can still match exact hashes; an unmatched unsupported payload remains incomplete evidence. Unsafe archives, host-escaping links, excessive shapes/counts and object/pickle-based numeric loading are rejected or bounded. PyTorch pickle is never executed.

## How the comparison works

The checker gathers weight files, fingerprints their contents, and searches indexed fingerprints in SQLite. It does not load the model into a machine-learning framework, run the agent, or play a game.

1. **Whole-file SHA-256.** Every byte contributes to the hash. Copying a file and changing its filename, Docker location, launcher or surrounding code leaves this hash unchanged. `exact_bytes` reports equality to an indexed file hash. For most public LLM references, the reference hash comes from the hosting provider's content metadata; the submitted hash is calculated locally.
2. **Full tensor equality.** Supported files are read as numeric tensors. A tensor fingerprint combines its numeric dtype, dimensions and a hash of all its stored values. The sorted multiset of tensor fingerprints ignores parameter names, tensor order and ordinary metadata, while retaining duplicate tensors. `same_tensor_values` can therefore catch a reserialized model with the same arrays. Dtype conversion, transposition or a different representation can prevent equality even when the model behaves similarly.
3. **Partial full-tensor reuse.** `shared_tensor` reports informative tensors that are identical. PyTorch ZIP checkpoints have analogous `same_pytorch_storage` and `shared_storage` methods. The checkpoint pickle is never executed; raw storage equality does not establish the same architecture.
4. **Numerically close weights.** For fully indexed supported float tensors, the checker keeps up to 512 deterministic samples per informative tensor. Equal names, shapes and dtypes, relative L2 at most 0.01, and cosine at least 0.999 produce `sampled_weight_similarity`. These are samples, not a comparison of every value.
5. **LLM tensor prefixes.** Public LLM references can also contain up to eight informative prefixes selected from tensors distributed through the file. Local scans sample all supported tensors. At least four reference samples and at least 95% agreement with the indexed sample set produce `sampled_llm_tensor_overlap`. Prefixes retain dtype and dimensions but ignore tensor names. They can catch ordinary repacking when the reference has no full tensor fingerprint. Unsampled values remain unverified.
6. **Retained LoRA factor samples.** `sampled_lora_rank_overlap` compares 64 retained values from each suitable small-rank matrix, keeping the large dimension and dtype while ignoring the small rank dimension. It uses matrix geometry rather than parameter names. For example, retaining the first 31 rows of a rank-32 A factor and the first 31 columns of its B factor preserves these samples. At least four reference factor samples and 95% agreement are required. This catches that leading-factor trimming pattern; arbitrary rank recompression, factor rotations, transposes or a different crop can escape it. It never claims that complete matrices or effective LoRA deltas are equal.
7. **Opaque binary fallback.** Older unsupported formats can produce exact-file matches or shared informative 64 KiB blocks. At least three blocks are required. Insertions, recompression and alignment changes can defeat this fallback. Quantized GGUF receives exact-byte comparison; this release does not decode its quantized values for numerical comparison.

Shared initialization, a common frozen base, training checkpoints from the same run, or explicitly permitted reuse can explain a match. Similar architecture, the same framework, identical adapter configuration and copied source alone do not trigger the default weight comparison. The result is evidence for organizer review, not an automatic plagiarism finding.

For the rank-aware method, a suitable matrix has two dimensions, both at least eight; the smaller is at most 256, and the larger is at least twice it. A-like factors sample the first 64 values from the leading rank row. B-like factors sample the top-left 8 × 8 block. Removing the final row/column changes file hashes and whole tensor shapes, but preserves these retained values. Rank below eight, arbitrary component removal, a rotated factor basis, or samples that are constant/nonfinite do not receive this coverage.

## Responses, exit codes and agent integration

The process prints one JSON object to stdout. Parse that object and retain the exit code. Invalid command-line syntax uses argparse's ordinary stderr/exit behavior; recognized processing failures return JSON.

| Exit | JSON status | Interpretation |
| --- | --- | --- |
| 0 | `no_match_in_index` | No evidence against the selected index, with meaningful supported weights inspected. This does not establish originality. |
| 10 | `review_required` | At least one reference matched. Review the method, source, permitted reuse and coverage. |
| 20 | `inconclusive` | No match, but weights were absent, unsupported, incompletely inspected, or the selected reference scope was empty. |
| 2 | `error` | Bad input, scope mismatch, missing database, malformed archive/resource rejection or another recognized processing failure. |

A shortened positive response has this structure; source IDs and hashes below are illustrative:

```json
{
  "schema_version": 1,
  "status": "review_required",
  "game": "uno",
  "plagiarism_verdict": null,
  "comparison_mode": "weights_only",
  "reference_scope": "all_indexed",
  "matches": [
    {
      "submitted_path": "team.tar!merged/app/weights/adapter_model.safetensors",
      "reference_sha256": "REFERENCE_FILE_SHA256",
      "method": "exact_bytes",
      "evidence": {"sha256": "REFERENCE_FILE_SHA256", "size": 4096},
      "references": [
        {
          "id": "PUBLIC_SOURCE_ID",
          "game": "llm",
          "label": "Published reference",
          "url": "https://huggingface.co/OWNER/MODEL",
          "license": "unknown",
          "category": "public_llm_reference",
          "path": "adapter_model.safetensors",
          "details": "JSON-encoded provenance"
        }
      ]
    }
  ],
  "match_count": 1,
  "matches_truncated": false,
  "warnings": [],
  "elapsed_seconds": 0.1
}
```

The real response also includes:

- `submission`: the absolute local input path, or verified repository URL and commit for `check-repo`.
- `weight_scope`: selected model file paths, selection rules and missing-file warnings.
- `coverage.inspected_artifacts`: files/internal payloads inspected, not a count of independent models.
- `coverage.tensor_inspection_complete`: whether the submitted selected payloads were fully decoded as supported tensors. This does **not** say all public references have full tensor fingerprints.
- `coverage.database`: selected game plus shared LLM sources, repositories, artifacts and categories.
- `coverage.llm_references`: separate full-tensor, sampled-tensor and exact-only reference counts.
- `sdk_contract`, `source_archive`, `docker_context`: optional capture and scope metadata. Admission, ownership, gameplay and compliance remain separate.
- `exempt_sdk_source`: exact starter-code exemptions in legacy source inspection.
- `exempt_base_weights`: exact frozen chess base snapshots recognized separately from trainable weights.
- `repository_capture`: fixed-commit identity and archive hash for explicit online repository intake.

Other shortened response examples:

```json
{"status":"no_match_in_index","plagiarism_verdict":null,"match_count":0,"matches":[]}
```

```json
{"status":"inconclusive","plagiarism_verdict":null,"match_count":0,"matches":[],"warnings":["No model-weight payloads found; source code is not compared"]}
```

```json
{"schema_version":1,"status":"error","error":"weight input must exist and be a regular file/folder"}
```

`references[].details` is stored as a JSON string; decode it if the agent needs the revision/base/rank information. `--limit` truncates the returned evidence, not the search. Multiple methods and aliases can match one file; `match_count` is evidence entries, not a count of plagiarized models. Sample-only references without a verified whole-file SHA-256 use `reference_sha256: null` and expose a separate sample fingerprint in `evidence`; never present that fingerprint as a complete weight-file hash.

Selected paths can include probed metadata/source that produces no weight fingerprint. Use `coverage.inspected_artifacts` and the warnings rather than assuming every selected path is a numeric model. Giving a valid tensor file a metadata-looking name inside a model folder does not exempt it from comparison.

```python
import json, subprocess, sys
from pathlib import Path

def check_submission(filename, game, checker_folder):
    checker = Path(checker_folder).resolve() / "check_model.py"
    result = subprocess.run(
        [sys.executable, str(checker), str(Path(filename).resolve()),
         "--game", game],
        capture_output=True, text=True, timeout=300,
    )
    if not result.stdout.strip():
        raise RuntimeError(result.stderr)
    return result.returncode, json.loads(result.stdout)
```

Use a larger organizer-controlled timeout for multi-gigabyte inputs. Treat `review_required` as a review queue and `inconclusive` as incomplete evidence; do not convert either into an automatic disqualification or an originality certificate.

## Compare participants to each other

Use a private copy of the shipped database. Check a submission before adding it, otherwise it can match itself.

```powershell
Copy-Item chroma_guard/data/references.sqlite3 private.sqlite3
python check_model.py add "C:\captured\team-a" --game uno --id team-a-v1 --label "Team A v1" --db private.sqlite3
python check_model.py "C:\captured\team-b" --game uno --db private.sqlite3
python check_model.py "C:\captured\team-a" --game uno --exclude-source team-a-v1 --db private.sqlite3
```

`--exclude-source` excludes one ID. Give every immutable participant version a distinct ID and implement team/version exclusion in organizer orchestration. Do not publish participant captures or include them in the public package. Adding local supported tensors supplies full fingerprints even when comparable public references were sampled only.

## Limits, failure cases and practical review

A renamed filename or changed launcher does not hide identical weights. Fresh weights with reused framework/architecture code are not a default weight match. An unsupported serialized payload remains incomplete. Samples can miss changes outside sampled positions, or reflect shared initialization. Quantization, distillation, heavy retraining, factor rotations, transposes, reordering factor components, and merging an adapter into a base can escape numerical comparison. The checker does not prove learning, strength, ownership or provenance from behavior.

Inspect warnings, scope, source links and fingerprint coverage before deciding what the evidence means. Capture actual weight bytes rather than Git LFS pointers or mutable download instructions. Retain immutable participant versions and source identities.

## Repository coverage

The [linked database list](UNO_REPOSITORIES.md) contains 37 game-specific repository URLs and 186 shared LLM repository URLs. This is an index snapshot, not every online model. Do not count the many experiment/checkpoint variants as independent strong chess models.

## Security audit and hardening (1.5.1)

Read the [adversarial audit](PENTEST.md) before interpreting a no-match result. The audit reproduces 21 generated cases and five real public-adapter cases. Seven missed-copy cases were closed by detection or an inconclusive result, and two malformed-input JSON failures were fixed. Six representation/sampling evasions remain demonstrated.

Default saved-image checks now discover recognizable model-file extensions throughout the final image as well as application roots. Explicit `--image-root` settings remain restrictive. The response lists additional paths in `docker_context.out_of_root_model_files_inspected`. Arbitrary renamed/encoded data outside selected paths can still escape static selection. Directory discovery is capped at 100,000 entries.

`sampled_tensor_similarity_ignoring_names` pairs at least two and at most 128 informative tensor sketches one-to-one using matching shapes/dtypes and the existing per-pair 1% relative-L2 / 0.999-cosine thresholds. It helps with tiny perturbations plus tensor renaming for full references, but does not repair the 178 sampled-only references or establish full equality.

`coverage.originality_established` is always `false`; `coverage.known_evasion_limits` summarizes remaining limitations. `tensor_inspection_complete` means the selected format could be parsed, not that all runtime weights were found or originality established. Handle exit 2/error and exit 20/inconclusive as failed or pending review, and keep organizer-controlled game, database, exclusions, roots and license filters outside participant control.

## Updated SDK contracts (14 October 2026)

The [read-only SDK review](SDK_REVIEW_2026_10_14.md) records exact revisions, current submission forms, anti-evasion recommendations and false-positive handling. UNO/Bluff now document immutable image-digest intake; the inspector checks an organizer-captured local image export. Chess supports ranks 1–32, captures an adapter directory and serves it separately from the harness. Official adapter registry/training-checkpoint compatibility and external-adapter reuse policy remain pending. Algorithms and null adapters must not receive plagiarism accusations merely for lacking weights.


## Expanded evidence collection in version 1.6.0

Compare the selected weights against another captured model and a private team
index, then save the organizer-produced packet:

```powershell
python check_model.py "C:\captures\team-b.tar" --game uno --against "C:\captures\team-a.tar" --against-db private.sqlite3 --report "C:\review\team-b.json"
python check_model.py "C:\captures\team-b.tar" --game uno --online --hf-search uno --online-max-repos 50 --online-db private-hf.sqlite3
```

Local comparison captures are temporarily indexed; additional databases are
read-only. Explicit online lookup searches bounded public Hugging Face metadata
and compares locally. Participant bytes, hashes and paths are never uploaded.
Online searches can miss gated, historical, irrelevant or undiscovered models;
failures are included and an unmatched incomplete search is inconclusive.
`--online-sample` and `--online-full-budget-mb` explicitly enhance eligible public
references. Metadata hashes alone do not detect repacked weights.

New `same_numeric_values`, `same_flat_numeric_values` and
`same_matrix_values_up_to_transpose` observations compare informative finite tensor
values across lossless dtype changes, reshaping and transpose. They can describe
only part of a model. Standard PEFT full-reference factors additionally support
`sampled_lora_product_similarity`: compare limited unscaled B@A projections and a
full product norm to catch tested scaling/permutation/rotation changes. This does
not prove full update equality, loader compatibility or copied training. Advanced
features are bounded and do not upgrade sampled-only references to full coverage.

The response adds selected `artifact_inventory`, per-match `evidence_class`,
`cheating_established:false`, `human_decision:null`, alternative explanations,
`additional_comparisons`, optional `online_lookup` and a versioned `evidence_packet`
with index checksums. `review_policy.automatic_penalty` is false. Optional
`--provenance` hashes training records without embedding contents or authenticating
their claims. These records can support human review but can also be fabricated.

Independently deterministic training and different-seed convergence can both
produce matches. Shared initialization/components, permitted reuse and exact
uninformative payloads require careful human interpretation. A positive result
never establishes guilt; missing weights or no match never establishes originality.
Read [the detailed evidence guide](EVIDENCE.md),
[FP/FN stress results](STRESS_TESTING.md) and [agent instructions](../AGENTS.md) for
numerical thresholds, privacy, bounds, remaining misses and the human workflow.
