# Updated SDK review: preventing evasion and false accusations

Current 1.6.0 evidence methods and FP/FN validation are documented in [EVIDENCE.md](EVIDENCE.md) and [STRESS_TESTING.md](STRESS_TESTING.md). Earlier release results below remain dated history.

Reviewed 14 October 2026. Participant SDKs were read only: no edits, commits, builds or execution. Machine evidence: [snapshot identities](reports/sdk_review_20261014.json).

| SDK | Reviewed immutable commit | Submission contract |
| --- | --- | --- |
| UNO | `c97cdb1dfe0cc6fc1cbcc24bac0f86a391b3d35e` | [Submission](https://github.com/PRISM-TT/unoSDK/blob/c97cdb1dfe0cc6fc1cbcc24bac0f86a391b3d35e/docs/submission.md), [Docker contract](https://github.com/PRISM-TT/unoSDK/blob/c97cdb1dfe0cc6fc1cbcc24bac0f86a391b3d35e/docs/docker-submission.md) |
| Bluff | `ebe45a0b09fdac145701ccf6c89e022dc4953955` | [Submission](https://github.com/PRISM-TT/bluffSDK/blob/ebe45a0b09fdac145701ccf6c89e022dc4953955/docs/submission.md), [Docker contract](https://github.com/PRISM-TT/bluffSDK/blob/ebe45a0b09fdac145701ccf6c89e022dc4953955/docs/docker-submission.md) |
| Chess | `4247ae7fe49f26e11510db07a837ce4d7db67416` | [Rules](https://github.com/PRISM-TT/chessSDK/blob/4247ae7fe49f26e11510db07a837ce4d7db67416/rules/RULES.md), [Capture and adapter contract](https://github.com/PRISM-TT/chessSDK/blob/4247ae7fe49f26e11510db07a837ce4d7db67416/docs/docker.md) |

## What changed the recommendations

**UNO and Bluff:** final runtime submissions are Linux/amd64 images identified by immutable registry digests. Runtime Internet access/downloads are unavailable under the documented contract. Both allow algorithms and non-language ML within 1 GiB RAM, 1 GiB VRAM and a 1.5 GiB complete-source/image ceiling. An algorithm with no trainable weights is not inherently a plagiarism violation. Source provenance accompanies the runtime artifact and does not replace its digest. UNO's example model manifest uses objects containing `path` and marks build-generated verification weights.

**Chess:** LoRA rank is now **1 through 32**, not fixed at 31. The manifest uses `protocol`, `model_id`, `adapter`, `harness_config`; `adapter` is a captured directory or null. Adapter directories contain `adapter_model.safetensors` and `adapter_config.json`. The organizer serves the selected frozen base and captured adapter; the participant harness does not load a custom model/adapter during hosted play. The documented intake rejects variable-rank patterns, DoRA and `modules_to_save`; registry tensor names/shapes/dtypes/finite values/caps must also be checked. The required registry and original training-checkpoint compatibility are still pending, and the published catalog keeps adapter capture gated. The four frozen GGUF identities match all four hashes, revisions, filenames and sizes already in our catalog.

**Policy remains separate from identity:** the Chess rules explicitly leave external trained-adapter reuse and other provenance edge cases awaiting organizer publication. A public adapter match proves or suggests reuse; it does not settle whether reuse violates the rules. A final-move evidence request also does not certify tool/engine provenance. We reviewed participant documents, not a deployed evaluator; enforcement described there is not a verified production guarantee.

## How to close each demonstrated bypass

| Bypass | Recommended defense | What the updated SDK helps with |
| --- | --- | --- |
| Reciprocal scaling, paired rank permutation or factor rotations | Compare the effective update per matched module, including the serving loader's scaling/config semantics. Use invariant/projection screening, then a full numerical confirmation. | Chess supplies a canonical, organizer-loaded adapter, making trusted module pairing practical. Strict shapes alone do not prevent equivalent factors. |
| Tiny edits at public sample positions | Fully acquire priority adapters; compare all numeric values approximately, plus multiple distributed or private numeric sketches. Public exact prefix hashes alone remain easy to target. | Same fixed capture/serving identity can bind the checked adapter to the one used. Eight full/178 sampled public artifacts remain the current coverage; this upgrade is not implemented yet. |
| Lossless dtype changes | Enforce allowed dtype during admission, then use a safe canonical numerical representation for comparison. | Chess's final per-base dtype registry will help once published. No guessed dtype rule should be imposed now. |
| Transposition/flattening plus a custom loader | Validate canonical tensor names/shapes and compare what the trusted loader actually loads. | Chess organizer loading prevents a harness-side custom adapter reconstruction in hosted play. The registry remains pending. UNO/Bluff allow custom architectures/loaders, so these need a controlled runtime weight inventory rather than a blanket shape ban. |
| Runtime downloads or switching files after inspection | Freeze images by registry manifest digest and Chess captures by exact Git commit plus adapter SHA-256; run those exact artifacts offline. | Both tracks document no runtime Internet; Chess's inference request cannot select another model or adapter. Embedded decryption/reconstruction remains possible in flexible UNO/Bluff agents. |
| Decoy model plus weights elsewhere | Inspect the final image, follow verified model declarations, and reconcile discovered weights with actual loader use. Keep missing/unsupported artifacts inconclusive. | The checker already searches known extensions outside default roots. Updated model-object and adapter-directory parsing prevents incorrect selection/missing-file reports. |

### Efficient effective-LoRA comparison

Let a standard validated LoRA update be `D = s * B @ A`, where `s` must match the actual loader's interpretation of alpha/rank and other permitted config settings. A useful exact-algebra confirmation uses small Gram matrices rather than allocating the dense update:

`||D1-D2||F² = s1² tr((A1 A1ᵀ)(B1ᵀ B1)) + s2² tr((A2 A2ᵀ)(B2ᵀ B2)) - 2 s1 s2 tr((A1 A2ᵀ)(B2ᵀ B1))`.

At ranks no larger than 32, these intermediate matrices have at most 32×32 entries, although complete factor values still have to be read. This is a proposed comparison extension, not an implemented feature or benchmark. Use stable accumulation, cancellation-aware tolerances, valid pair/module/base identities, and independent-training controls. Do not interpret equality of zero/inactive updates as copied training. Projections can screen candidates cheaply but are not whole-update equality proofs.

## Avoiding false positives

1. **Keep evidence and disciplinary decisions separate.** Whole-file SHA equality establishes the same payload. Full tensor equality establishes the same stored tensors. Neither proves ownership, use during play or a policy violation. Sample/partial matches are screening signals. The checker continues to set `plagiarism_verdict: null` and `originality_established: false`.
2. **Compare trainable additions, not the allowed shared base.** The four approved complete-file base identities are already exempted for Chess/LLM. Base labels and filenames are not sufficient exemptions. Common embeddings, normalization constants, zeros and SDK source should not drive a trained-weight accusation.
3. **Treat SDK fixtures explicitly.** UNO's seeded untrained policy and Bluff's seeded synthetic-trained CUDA example are verification artifacts. Organizers should state whether fixture reuse is allowed and publish exact payload/canonical fingerprints for any allowed exemption. Never exempt every file from an SDK repository: Bluff also bundles competitive agents. Never trust a participant's `purpose` or `generated_at_build` label to exempt bytes.
4. **Separate present weights from used weights.** An unused example or stale model in a source checkout may match despite not serving the agent. Prefer the final UNO/Bluff runtime image and a trusted loading inventory. For Chess, compare the exact captured adapter served by the organizer; unrelated harness assets do not replace that selection.
5. **Require substantial, informative overlap for approximate claims.** Filter constant/zero tensors, shared initialization and tiny buffers. Account for how many independent learned modules and what fraction of their parameters match. One shared tensor deserves investigation, not automatic disqualification. Some legitimate policies are a single large Q-table, so a universal “three tensors minimum” would also miss important cases.
6. **Calibrate per base, rank, dtype and model family.** Include independent training on the same architecture/data, common seeds/initialization, common pretrained layers, public fixture reuse, small legitimate fine-tunes and genuine copied controls. The existing 1% L2 / 0.999 cosine bounds are screening settings, not proven universal thresholds. Evaluate the joint false-positive rate across all comparisons, not one isolated pair.
7. **Preserve provenance and permit review.** Use training scripts/configs, seeds, intermediate checkpoints and logs as corroborating evidence. Those can be fabricated and are not proof by themselves. Let teams explain declared lawful/allowed reuse before an organizer decision.
8. **No weights is not automatically cheating.** UNO/Bluff algorithms are allowed, and Chess's null adapter is explicitly supported. The weight service reports insufficient/not-applicable weight evidence as inconclusive; admission should interpret that according to the declared track and trusted runtime, not treat it as a copied-model verdict.

The new generated controls observed zero matches across 50 independently generated same-shape adapters, and no match for shared zero-initialized B factors with fresh A factors. This is a narrow regression result, **not a production false-positive rate or independent-training benchmark**. Existing exact-copy, code-reuse-with-fresh-weights, approved-base, metadata and partial-payload tests remain active.

## Checker compatibility fixed in 1.5.2

- Accept `models: ["relative/path"]` and `models: [{"path": "relative/path", ...}]`. Hints like build-generation or verification purpose do not suppress comparison. Unsafe or invalid object paths are rejected.
- Interpret a Chess adapter directory as its expected `adapter_model.safetensors` file, instead of incorrectly reporting the existing directory as a missing file. Preserve `model_id` and `adapter_directory` in the SDK summary. Null adapters remain weight-inconclusive with no plagiarism verdict. Legacy direct-file conveniences remain available; they are not official Chess admission formats.
- Folder, ZIP and source-TAR fixtures exercise the new forms; missing paths and unsafe inputs remain fail-closed. Config presence, LORA/rank/base validation and the full official tensor registry remain separate admission checks.

The checker still accepts a local saved image TAR, not a registry digest argument. A trusted organizer capture step must resolve the exact registry manifest digest, verify its layer blobs, and export the same final image for inspection. A TAR archive SHA-256 is **not** the registry manifest digest. GitHub source archives do not materialize LFS payloads; UNO/Bluff's size checker counts their declared sizes but does not prove retrieval. Inspect the final real image weights. Chess explicitly requires captured artifact contents rather than pointers.

The SDK's 1.5 GiB UNO/Bluff artifact ceiling is not the checker's member cap. Selected archived weights still have a 512 MiB per-member inspection cap; a permitted larger weight file can therefore produce error/inconclusive. Direct safetensors/GGUF streaming has separate 8 GiB/16 GiB bounds. Never call this a rules violation based solely on the checker's smaller resource limits.

The specialized retained-factor block heuristic currently skips rank dimensions below 8. Exact-byte and supported full-tensor comparisons still work for ranks 1–7, but the demonstrated rank-trimming heuristic is not coverage for every now-allowed rank. Effective-update comparison would address this with explicit valid A/B pairing. A rank-32 adapter no longer needs to be cropped merely to satisfy a rank-31 rule; the previous audit crop remains a representation-evasion experiment, not a current submission requirement.

## Validation and scope

All **202 tests passed** after the compatibility fixes (192 previous plus 10 new), including the 50-seed and shared-zero controls. The read-only SDK checkouts remained clean, and the four approved frozen base identities agreed exactly. Source snapshots and test manifests were inspected without importing SDK modules, executing starter agents, building Docker or connecting to inference services. The effective-update comparator, full-reference acquisition expansion, registry capture, runtime inventory, production admission and calibration are recommendations rather than completed features.
