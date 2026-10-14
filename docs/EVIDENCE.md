# Evidence collection and human review

Version 1.6.0. The scanner finds observations about weights; it cannot establish
who trained a model or whether a participant violated the published rules.
`plagiarism_verdict` and `human_decision` remain null. No automatic penalty is
implemented. A no-match result does not establish originality.

## Organizer workflow

Capture an immutable submission and record its registry digest or repository SHA.
Export registry images through a trusted organizer process before inspection; a
local Docker-save TAR hash is not its registry manifest digest. The scanner does
not pull registry digests, build containers, materialize Git LFS or execute models.
Organizer admission checks remain a separate service.

Run the public index first, then compare with previous captured models or a private
participant index. Check a submission before indexing it. Exclude its own versions
and permitted references deliberately; participants must not select the game,
index, exclusions or image roots. Keep private captures/indexes/reports out of Git.

```powershell
python check_model.py "C:\captures\team-b.tar" --game chess `
  --against "C:\captures\team-a.tar" --against-db "C:\private\teams.sqlite3" `
  --provenance "C:\captures\training-log.json" --report "C:\review\team-b.json"
```

`--against` accepts up to 32 local files, folders, source archives or saved images.
They are temporarily indexed without execution; their database checksum is saved
before cleanup. `--against-db` accepts up to 32 persistent additional indexes,
opened read-only. Additional comparisons repeat inspection of the submission, so
adding many indexes/captures costs time. Selected image roots apply to the inspected
submission; comparison images use ordinary default discovery. `--provenance` hashes
up to 32 regular files, each at most 64 MiB. It records identity only: logs can be
fabricated and are not authenticated by the scanner. No log contents are embedded.

The report is written atomically. Its destination cannot overwrite an inspected
input/index/provenance capture or sit inside an inspected folder. Archive members
are never extracted into host paths. Treat stdout JSON and the exit code together;
argument syntax errors from the command parser are separate usage errors.

## Reading the packet

| Field | Meaning |
| --- | --- |
| `matches`, `match_count`, `matches_truncated` | Observations and output limit; aliases/methods can repeat one artifact, so this is not a model or proof count. |
| `method`, `evidence`, `evidence_class` | Exact bytes, numeric/storage identity, partial overlap or limited sampled comparison. |
| `references` | Source URLs, origin paths, categories, recorded revisions/details and licenses; public availability does not imply permitted reuse. |
| `alternative_explanations` | Permitted reuse, independent deterministic training, shared initialization/components. |
| `artifact_inventory` | Selected payload paths, SHA-256, bytes, kind, decoded tensor bytes and advanced-module counts. |
| `evidence_packet` | Scanner version, UTC creation time, reference-index checksums and input-binding scope. |
| `additional_comparisons` | Per-index/capture subreports, retained even when the main match list is truncated. |
| `review_policy` | Null human decision, false automatic penalty/cheating establishment, no invented confidence percentage. |
| `coverage`, `warnings`, `online_lookup.failures` | Parsing/search limits; incomplete coverage must accompany findings. |

For directories, the packet binds selected weight files, not every repository file.
Keep the original immutable capture separately. Hashes are not a digital signature
or chain-of-custody service. A read-only scan assumes trusted, stable local captures
and organizer-managed indexes; concurrent mutation of captures/indexes is outside
that guarantee. Any supplementary source/index can contain incorrect provenance.

## New numerical comparisons

For informative finite float tensors up to 8 MiB each, lossless float64 conversion
normalizes storage dtype and signed zero without rounding other values.
`same_numeric_values` compares shape plus values; `same_flat_numeric_values`
compares the flattened sequence; `same_matrix_values_up_to_transpose` compares
two-dimensional values allowing transpose. These are **tensor-level observations**:
one retained tensor can match even if the rest of the model is different. A cast
that changes values, such as lossy F32-to-F16 conversion, need not match exactly.
Ordinary full-reference similarity may still find it when its dtype/shape agree.

For standard PEFT names ending in `.lora_A[.adapter].weight` and
`.lora_B[.adapter].weight`, bounded factor decoding can additionally screen
`sampled_lora_product_similarity`. Think of A and B as two pieces of an update.
Doubling A while halving B, or reordering matching rows/columns, changes the pieces
while keeping their product B@A. Comparing the product helps find this reuse.

The scanner computes a full unscaled product Frobenius norm from the factor Gram
matrices, plus up to 64 output rows projected onto eight deterministic input
vectors. It stores at most 512 sampled numbers per module, not the full product.
Same-sized products pair one-to-one when sample relative L2 is at most 1%, cosine
at least 0.999 and full norm difference at most 1%. A partial set of modules can
produce evidence. Nonfinite, constant/zero factors and inactive products do not
produce this similarity fingerprint; complete-file identity can still match
identical uninformative payloads and must be interpreted accordingly.

Bounds: 8 MiB/factor, at most 128 paired modules, comparison rank at most 128.
Streaming safetensors/GGUF rereads at most 128 MiB per file for these advanced
features. Other format readers retain their existing bounded input budgets. These
are comparison limits, **not SDK admission permissions**; Chess currently allows
ranks 1–32. Product screening is available only where full decoded factors were
indexed. The shipped index has numeric identities for 26 artifacts and bounded product samples for four artifacts. These are subsets of existing references, not extra models. 178 LLM identities remain sampled-only.

This is **unscaled B@A** evidence. Alpha/rank multipliers, rank patterns, DoRA,
loader configuration, arbitrary factor names, merged/quantized models and full
functional equivalence are not certified. Public deterministic sample locations
can be targeted; sampled-only prefix edits and a real cropped-plus-edited adapter
remain demonstrated misses. See [stress results](STRESS_TESTING.md).

## Explicit online lookup

```powershell
python check_model.py "C:\captures\adapter_model.safetensors" --game chess `
  --online --hf-search chess --online-max-repos 50 `
  --online-db "C:\private\hf.sqlite3" --report "C:\review\adapter.json"

python check_model.py sync-hf --db "C:\private\hf.sqlite3" `
  --hf-repo 4everStudent/Qwen3-4B-GRPO-chess-puzzle `
  --online-max-repos 1 --online-sample --online-full-budget-mb 16
```

Lookup queries public Hugging Face repository names/search metadata. **Participant
bytes, hashes, logs and paths are not uploaded or used in remote hash queries.**
After discovery, comparison happens locally. Exact hashes come from LFS hosting
metadata. They are not independently downloaded-byte proof until successful full
acquisition is recorded in `details.independently_verified_sha256s`. Optional
adapter configuration fields are reference metadata, not submission verification.

Default searches are chess, uno, bluff and cheat, sorted by download count. Explicit
repositories are prioritized. Limits: 1–500 repositories, up to 16 searches of
128 characters, at most 100 results per query without pagination, 4 MiB/metadata
response and 20-second individual request timeout. Gated/private/historical models
can be absent. This is bounded discovery, not a global reverse-hash API or a search
of the whole Internet. Results can include irrelevant models and never override
the organizer's reuse policy.

Default mode downloads metadata only. `--online-sample` enhances supported
safetensors through bounded header/range acquisition. `--online-full-budget-mb`
allows 0–1024 MiB of attempted full acquisitions, with a 512 MiB per-file ceiling;
full downloads validate recorded size/SHA-256 and can reuse verified cache entries.
Larger files remain metadata/sample references. Budgets and timeouts are not an
overall wall-clock guarantee. Failed acquisition is reported, retains any available
exact metadata reference and makes an unmatched online check inconclusive.

## Avoiding wrongful conclusions

Human review should establish the applicable reuse rule, examine complete and
partial evidence separately, consider allowed bases/SDK fixtures/shared components,
and seek the participant's explanation and corroborating training history through
the organizer's process. Independent same-recipe runs can be exactly identical;
different training seeds can converge to sufficiently similar weights. The scanner
cannot distinguish these from copying on weights alone.

Multiple similarity methods on the same tensors are not independent proof. Missing
logs, failed parsing, online outages or no detected weights are not cheating.
UNO/Bluff algorithms and Chess null-adapter entries can legitimately have no trained
payload. Escalate uncertainty to a human; never turn exit 10 into disqualification.
Agent behavior is specified in [AGENTS.md](../AGENTS.md).
