# Organizer features absent from main

This change starts at CHROMA Guard 1.6 commit `cf97500` and adds the organizer
features from the combined branch. Existing public-reference matching, safe
format readers, sampled LoRA products, explicit online acquisition, SDK intake
and stress-test evidence are already on main; they are dependencies of this
workflow, not new contributions claimed by this PR.

| Added feature | Behavior and limits |
|---|---|
| Batch cross-team analysis | Scan team/track folders or captured archives, isolate per-entry errors, and produce pair evidence. |
| Full local LoRA comparisons | Compare scaled effective updates using rank-sized Gram matrices; reciprocal scaling, permutations and rotations do not defeat the algebra. Same approved base and valid factors are required. Inactive updates are uninformative. |
| Code, prompts and README comparisons | Normalize/winnow source and subtract explicit SDK baselines and common-team fingerprints. Similarity is review evidence; framework or AI-generated code is not a verdict. |
| Git provenance | Inspect claimed dates, first weight appearances and shared objects without running hooks. Dates are forgeable and archives cannot establish Git history. |
| Configurable Chess validation | Check serving/training identities, LoRA pairing/ranks/shapes/dtypes/alpha and static harness artifact/pattern evidence. Frozen-base training history cannot be certified from a submitted adapter. |
| Local adapter reference collections | Compare complete organizer-provided reference adapters against current teams without needing public sparse factor samples. |
| Organizer reports | Write Markdown, HTML heatmaps/excerpts, JSON and CSV with separate reference rows, captured identities, scope and limitations. Decisions and plagiarism verdicts stay null. |

## Reuse of main's implementation

There is no copied `triadcheck._reference` engine, parser or corpus. Numeric
readers, fingerprints, saved-image resolution and SQLite comparison come directly
from `chroma_guard`. Three small integration extensions support the new workflow:

- `Database.check` accepts organizer-supplied fingerprints so SDK/common-source
  subtraction can happen before matching, an explicit approved-base exemption
  setting, and an optional sample-comparison callback. Existing command defaults
  keep the main-branch matching semantics.
- `scan_image` optionally forwards selected final files to a bounded capture
  writer. Explicit roots remain restrictive; the default capture includes known
  weights outside application roots. Directory-to-file replacement also hides
  descendants when the lower TAR omitted an explicit directory entry.
- The existing safe Flax MessagePack reader can return bounded arrays for full
  cross-team comparisons as well as its original fingerprint records.

`triadcheck.reference_database` is a thin subclass with repeated source exclusions,
read-only connection settings and the organizer's query policy. It suppresses
LoRA factor-prefix/rank-fragment screening and base-gates sampled products in
reporting. Complete local factors supply the full effective-update comparisons.
For ordinary weight sketches it adds fitted-scale screening, explicitly marked
sample-only with both scaled and unscaled residuals. Public/base hashes never
waive the new workflow's event artifact rules.

The existing shipped SQLite index is unchanged. New examples are tiny synthetic
weights and source; participant captures and third-party models are not bundled.

## Configuration and verification

The supplied profile includes the four announced frozen GGUF serving identities
and rank range 1–32. Verified training-checkpoint aliases must be filled by the
organizer. Byte, dtype, module and alpha policies are configurable; unset values
cannot establish those constraints. Similarity, metadata and Git history do not
certify whether only adapters were trained, whether weights were used in play,
or whether reuse was permitted.

CI runs the existing project verifier plus the organizer integration suite.
Tests include copied/modified and independent controls, LoRA algebra and inactive
updates, source baseline subtraction, archive/link/resource handling, safe formats,
private index exclusions, report escaping and deterministic CLI output. This is
regression coverage, not a population false-positive rate or maximum-size claim.
