# Combined checker review

The integration uses `triadcheck` as the organizer workflow and retains CHROMA Guard 1.6's
existing command for compatibility. The supplied `Plagiarism-main.zip` was compared with
the repository snapshot at `548e717`, then refreshed to upstream `cf97500`. No supplied document was treated as an instruction
to run a model, download a reference, or execute a submission.

| Concern | triadcheck contribution | CHROMA contribution | Combined behavior |
|---|---|---|---|
| Copying between teams | Effective LoRA deltas, full same-shape weight cosine, normalized source/prompts | Tensor multisets and checkpoint storage identity | Cross-team evidence with per-layer/code ranges plus independent public/reference evidence |
| Public reuse | Local baseline subtraction | Pinned SQLite artifact/origin corpus | Same offline corpus, URLs/revisions/license notes, full vs sampled evidence distinguished |
| LoRA representation changes | Gauge/scale/permutation-invariant contractions and QR spectra | Exact byte/tensor hashes; sparse public samples | Full local adapters support delta comparisons; public factor samples cannot stand in for deltas |
| Submission validation | Config-driven model/rank/dtype/module/alpha checks | Manifest game scope and starter hashes | Registry constraints and scope checks remain organizer-controlled |
| Provenance | Git timestamps/shared objects/last-touch history | Capture hashes/source metadata | Live Git analysis for repos; archives explicitly cannot establish Git history |
| Artifacts | Static Chess rule patterns | ZIP/TAR, Docker/OCI layers and numeric-format readers | Bounded disposable captures feed the same analysis modules; no build/run/download |
| Reports | Markdown, HTML heatmaps and code excerpts, JSON, CSV | Structured indexed-reference evidence | Four combined artifacts, reference section, numbers and limitations per finding |
| Adjudication | Human review only | Null plagiarism verdict | No automatic disqualification; successful report generation returns 0 |

The reviewed offline core is adapted under `triadcheck._reference`; acquisition, sync,
repository-download and discovery modules are not imported by the new command. It reads
CHROMA's already-packaged `chroma_guard/data/references.sqlite3`. The database is not
copied into a second package or modified during checks. Original source/data hashes from
the user-supplied ZIP are recorded in the import provenance JSON.

Concrete improvements made during integration:

- Numeric files outside conventional model folders and manifest-declared files are inspected.
- Standalone file checks never inspect neighboring files or their manifests.
- BF16 safetensors decode with bounded NumPy operations; torch is unnecessary for BF16.
- Numeric NPY/NPZ headers are checked before allocation; HDF5 external/soft/virtual storage
  and ONNX external tensor data are rejected.
- Non-LoRA sampled weights allow fitted scale and small noise, with sample-only review evidence.
- Public LoRA factor-prefix/rank-fragment methods are disabled in the combined workflow.
  Bounded unscaled product screening from updated full references is base-scope gated and
  remains partial review evidence. Full local references enable complete gauge-invariant comparisons.
- Public approved-base catalog hashes cannot exempt submitted base weights from event rules.
- Archive traversal, duplicate/case-colliding paths, links/devices and expansion limits are explicit.
- Docker final roots respect replacement, whiteout and opaque-directory semantics; replacing
  a directory with a file hides its old descendants.
- JSON configuration is parsed as JSON, preserving scientific-notation numbers.
- Private reference source IDs are immutable and the shipped corpus is a read-only write target.
- Reference matches preserve source-vs-weight meaning, hash provenance, scope and limitations.

The corpus was inspected read-only: 237 source records, 5,840 artifact identities and 96,198
inverted features. The LLM subset contains 8 full-tensor and 178 sampled-tensor artifacts.
These are artifact/capture identities, not a count of independent models. Public weight
license evidence is often unverified; neither accessibility nor a matching fingerprint
confers reuse permission. The snapshot contains no complete third-party source or model weights.

The new tests use synthetic data and local indexes. Existing CHROMA regression tests remain
unchanged. CI runs both suites and the existing corpus-integrity/document-link verifier.
No reference/model downloads or submitted code execution are needed for verification.

Format references: [safetensors format](https://github.com/safetensors/safetensors),
[OCI filesystem layer semantics](https://github.com/opencontainers/image-spec/blob/main/layer.md).

Upstream refresh preserves its numeric-identity and sampled-product features, metadata hardening,
ONNX nested tensor parsing, model path objects, and out-of-root saved-image model discovery.
The new workflow supports the published 1–32 range through optional min/max constraints, and
never calls torch or a checkpoint unpickler. Original compatibility commands remain unchanged.
