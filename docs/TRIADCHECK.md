# triadcheck

Offline evidence collection for TechTatva **Triad Tactics** organizers. Python 3.11+.
`triadcheck` never runs participant code, calls an inference service, downloads models,
or disqualifies a team. A severity of `high` means prioritize human review.

This workflow adds organizer features to the existing CHROMA Guard 1.6 reference core.
The existing `chroma-guard` command remains available; `triadcheck run` produces the combined organizer report.

## Install and run

From the repository root:

```sh
python -m pip install -e ".[test]"
triadcheck run --submissions ./submissions --config ./config.triadcheck.yaml --baseline ./chessSDK-codex-chess-participant-sdk.zip --out ./report
```

Install from an organizer-managed local wheelhouse with `pip --no-index --find-links`
when the installation machine must also be offline. The scanner itself always runs offline.
No model registry identities are resolved over the network.

The expected layout is:

```text
submissions/
  team-name/
    chess/
      submission.json
      harness.py
      assets/adapter/
        adapter_config.json
        adapter_model.safetensors
    uno/
      agent.py
      weights.npz
    bluff/
      agent.py
```

Track names are case insensitive. Missing tracks are allowed. Chess without an adapter
should declare `"adapter": null`. With an adapter, declare `"adapter": "assets/adapter"`.
`submission.json` must contain `protocol`, `model_id`, `adapter`, and `harness_config`.
Repos should be independent Git repositories, rather than directories within one parent repo.

Subcommands accept the same inputs:

```sh
triadcheck adapters --submissions ./submissions --config config.yaml --out ./report-adapters
triadcheck code --submissions ./submissions --config config.yaml --baseline ./sdk.zip --baseline ./other-baseline --workers 4 --out ./report-code
triadcheck git --submissions ./submissions --config config.yaml --baseline ./sdk.zip --out ./report-git
triadcheck scan --submissions ./submissions --config config.yaml --baseline ./sdk.zip --out ./report-scan
triadcheck weights --submissions ./submissions --config config.yaml --out ./report-weights
```

`run` performs the original six modules plus indexed/local reference analysis. `adapters` combines validation and cross-team similarity.
`--baseline` is repeatable and accepts ZIPs or directories. ZIP members are read in place,
never extracted. A missing/broken baseline is an input error, since silent loss of SDK
subtraction would mislead reviewers. Without a baseline, the report explicitly states
that only common-team subtraction is available.

Exit status is **0** when reports were written, even with review/high findings or incomplete
repo scans; **2** for invalid global configuration/input. Findings never drive disqualification.
An incomplete scan is visible in the team table and must not be interpreted as a clean result.

## Configure before the event

Copy `config.triadcheck.yaml` (JSON is also accepted). The example contains the four serving
identities supplied in the specification. **Organizers must populate the verified HF training
checkpoint names in each `base_model_name_or_path` list.** They are deliberately empty:
the GGUF serving repository does not establish the adapter's training base. Unknown,
ambiguous, or inconsistent serving/training identities are flagged and excluded from
effective-update comparisons. Do not treat an empty comparison as evidence of independence.

```yaml
models:
  approved-model:
    repo: organizer/approved-GGUF
    filename: approved-Q4_K_M.gguf
    model_id_aliases: [approved, organizer-serving-id]
    base_model_name_or_path: [verified-owner/verified-training-checkpoint]
    # Optional exact layer names and exact tensor-name -> shape mapping:
    expected_modules: [base_model.model.layers.0.self_attn.q_proj]
    tensor_shapes:
      base_model.model.layers.0.self_attn.q_proj.lora_A.weight: [31, 128]
      base_model.model.layers.0.self_attn.q_proj.lora_B.weight: [128, 31]
adapter:
  rank: 31
  max_bytes: null
  dtype: null
  target_modules: null
  lora_alpha_min: null
  lora_alpha_max: null
```

The registry key, `repo`, and `model_id_aliases` are accepted serving IDs. Base checkpoint
values must match the configured list exactly. The serving `filename` is informational;
base weights must not be submitted. Expected tensor shapes are exact and optional.
The supplied config and library defaults use the current SDK range **1–32**:
`rank: null`, `min_rank: 1`, `max_rank: 32`.
Organizers can still set an exact rank when their published policy requires it. Null
rank/byte/dtype/module/alpha limits skip their respective check; shape consistency with
the adapter's own declared positive rank is always checked. Dtype accepts safetensors
names (`F32`, `F16`, `BF16`) or NumPy-style names (`float32`, `float16`, `bfloat16`).

The default window is October 14, 2026 at 13:00 IST through October 15 at 13:00 IST
(07:30 UTC each day). Naive configured times are interpreted as IST; explicit offsets
are respected. Commits exactly on the bounds are allowed. Every date mismatch is flagged
by default; `git.date_mismatch_seconds` can allow a tolerance.

`ignore_globs` apply to working-tree scans. `.git`, vendor, node_modules, virtual environments,
build output, minified/generated sources and lockfiles are excluded from code analysis.
Git provenance deliberately examines reachable historical objects even for ignored paths.
Symlinks are never followed. Source, adapter-tensor, and weight-file/tensor limits are
configurable; exceeding a scan limit produces an incomplete/review signal.

## How to interpret scores

Adapter validation records byte hash, per-tensor hashes, dtype, A/B dimensions, alpha,
target modules, actual layer coverage, effective numerical ranks and singular spectra.
Nonfinite values, incomplete Git LFS checkouts, unknown bases, shape/rank mismatches,
DoRA, rank/alpha overrides, learned bias, and extra saved modules are flagged. Nonstandard
adapter semantics are excluded from effective-update comparison rather than scored with
the wrong formula. SVD-balanced factors are always labeled **weak signal**: they do not
prove truncation or prior training.

Adapter similarities use `delta = scale * B @ A`, where scale is `alpha/r` or
`alpha/sqrt(r)` for rsLoRA. Frobenius contractions use rank-sized Gram matrices; the
full dense delta is never created. Singular values come from the reduced QR core.
No numerical similarity is computed directly between A and B factors. Tensor hashes
are byte-identity evidence, not a gauge-invariant metric. Zero updates have undefined
cosine, recorded as null; identical adapter files are still reported as duplicates.
Scaling, invertible gauge changes and component permutations cannot hide a common delta.
Changed rank and subset coverage are shown alongside per-layer cosine evidence.
The scaling conventions follow [PEFT's LoRA documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).

Default adapter thresholds are **0.95 high / 0.80 review**. A pair's ranking score is the
maximum of mean, norm-product-weighted mean, and best-layer cosine. This intentionally
detects a copied subset even when most layers differ. Always inspect mean/median,
shared-layer count, total coverage and fraction above the high threshold before deciding.
Different bases are never compared. No shared comparable layers produces a null score.

The empirical background reports all observed same-base pair means, percentile, and
z-score when at least three nonconstant observations exist. **Unrelated status is unknown**;
the distribution includes suspicious pairs and the pair itself. Small cohorts cannot
calibrate significance. A random high-dimensional delta often has near-zero cosine, but
independent training on common data can correlate. The tool does not claim a universal
null distribution, statistically calibrated probability, or proof of copying.

Code scores use deterministic SHA256 token k-grams and rightmost-minimum winnowing.
Python AST normalization drops docstrings/comments and replaces names/literals. Other
languages use a regex lexer. Function-block structural hashes detect reordered functions.
Prompt/string whitespace-normalized identity and word k-grams, plus README word fingerprints,
are compared separately. Scores use Sørensen–Dice overlap (`2*shared/(left+right)`). The
pair score is the maximum of aggregate category scores and best file/category score,
so a copied file or prompt is visible despite surrounding unrelated code.

Default code thresholds are **0.70 high / 0.40 review**. SDK fingerprints are removed,
as are fingerprints in **more than** `code.common_teams` teams (default 3), counting teams
once across all tracks. Structural/identity signals cannot bypass this subtraction.
Comparisons include cross-track pairs between different teams. By default, organizer
metadata files (`submission.json`, `adapter_config.json`) are excluded from creative-code
scoring through `code.metadata_filenames`; set it to `[]` to include them. Structural
fingerprints require `code.min_tokens` tokens (default 30), helping avoid tiny-assignment
false positives. Code multiprocessing is selected with `code.workers` or `--workers`;
results are ordered deterministically. Names, literal normalization, short functions,
and common idioms can still cause false positives. Inspect actual line excerpts.

UNO/Bluff weights have streamed file SHA256 and per-tensor hashes for safely readable
formats. Same-shape tensor comparisons record cosine, best scale and residual after
scaling; identical files are detected even when tensor extraction is unsupported.
Constant tensors, common initialization and shared permissible pretrained models can
align without copying. Language-model tensor names, GGUF files and architecture metadata
are rule-review signals, not definitive identification of every possible LM architecture.

## Supported weight formats and safety boundaries

* Safetensors and NPZ: supported with core dependencies. NPZ uses `allow_pickle=False`.
* BF16 safetensors: bounded NumPy decoding to float32; torch is not required.
* PT/PTH/checkpoints: informative raw ZIP storage hashes and multisets, without unpickling
  or loading torch. Tensor shapes/loader semantics remain unverified; near-numeric comparisons
  require a supported numeric export such as safetensors or NPZ.
* ONNX: included in this combined package; initializer tensors only, no execution. External tensor
  data is refused so submissions cannot redirect inspection outside the repo.
* Pickle: a bounded opcode parser inspects plain numeric NumPy arrays and nested weight
  dictionaries (protocols 3–5). It never invokes serialized globals, functions or classes.
  Object arrays, custom estimators and unsupported opcodes are refused with file hash only.
* HDF5, NPY, numeric CSV, supported JSON policy schemas and Flax MessagePack: numeric readers;
  HDF5 links/external/virtual storage, object arrays and unsupported extensions are refused.
* Floating-point GGUF: bounded header parsing and tensor inspection. Quantized GGUF has
  complete-file matching only and explicit numerical-coverage limitations.
* Joblib and unsupported custom formats: file hash only; tensor analysis is explicitly incomplete. Arbitrary
  pickle objects are never deserialized. Convert trusted numeric weights to safetensors/NPZ in a
  separate organizer-controlled process if tensor comparison is required.

The tool does not claim to sandbox vulnerabilities in native parsers or optional loaders.
Run analysis on an organizer review machine with current dependencies and appropriate
memory/process controls. Files are not modified; only the requested output directory is
written. No Git checkout, clean, reset, filters, or hooks are invoked; fsmonitor is disabled.

Chess compliance is a static pattern scan. It records rule IDs and file/line excerpts for
engine APIs/names/search patterns, executables, NNUE, books/tablebases, extra weight
artifacts, model imports/loaders, network/download calls, and possible code-selected move
fallbacks. Artifacts without source lines have file/magic/size evidence. Imports can be
legitimate approved-model loading; a fallback is `review`. SDK-baseline network lines and
explicit, narrow `scan.allowed_gateway_patterns` are informational. Broad gateway patterns
can hide violations, so validate them against the official SDK. Dynamic imports, obfuscation,
runtime behavior and actual move dependence require human/runtime review elsewhere.

## Outputs

Every subcommand writes:

* `summary.md`: team table, top-K ranked suspicious pairs, every finding grouped by team,
  and complete scan metadata/configuration.
* `report.html`: same evidence, adapter/code/weight heatmaps, expandable findings, and
  side-by-side code excerpts. Self contained; no scripts or external assets.
* `findings.json`: schema version 1, `adjudication: human_review_only`, team statuses,
  all findings, all pair scores, `reference_matches`, exact numbers and explicit limitations.
  `plagiarism_verdict` is always null.
* `pairs.csv`: every computed pair score, aggregates, background statistics and full
  evidence JSON. Null scores are blank; submitted spreadsheet formula prefixes are escaped.

Every finding has `team`, `track`, `module`, `severity`, `evidence`, `proves`, and
`does_not_prove`. Compliance findings also have a rule reference. High is prioritization,
review needs context, info is inventory/known baseline. No report contains a disqualification
decision. Broken repos are findings and do not stop the other repos.

## Offline demonstration and tests

The example contains three fake Chess entries, a fake SDK baseline, and UNO/Bluff weights.
Amber/Azure share adapters and renamed code; Coral is unrelated and has deliberate rule
patterns. No example is executed by the scanner.

```sh
python ./examples/triadcheck/generate.py
triadcheck run --submissions ./examples/triadcheck/submissions --config ./examples/triadcheck/config.yaml --baseline ./examples/triadcheck/baseline --out ./examples/triadcheck/report
python -m pytest ./tests/triadcheck -c ./pyproject.toml
```

`generate.py --git` can initialize only missing example Git repositories with synthetic
in-window history. Without that option, provenance is explicitly incomplete for the demo.
The fake base is approved only in the demo config, never in the real organizer registry.

Tests cover exact/alpha/gauge/permutation/rsLoRA/noisy copies, unrelated/truncated/subset
adapters, rank and shape failures, LFS/broken containers, core SVD correctness, baseline
subtraction, renamed/reordered code, prompts/README, compliance patterns, Git dates/shared
objects, weight scale/noise tolerance, refusal to execute pickle, parallel determinism,
broken-repo isolation, report escaping and deterministic end-to-end output.


## Combined reference and capture workflows

The existing SQLite corpus and CHROMA readers are shared, not duplicated. The base snapshot contains 237 source records
and 5,840 artifact identities. The LLM subset has 8 full-tensor and 178 sampled-tensor artifacts.
These are a finite provenance-bearing research snapshot; aliases/checkpoints are not independent
models and no match in the corpus can establish originality. Use `reference-stats` to inspect
the installed snapshot rather than assuming those counts will remain fixed.

```sh
triadcheck reference-stats --game chess
triadcheck catalog --game uno --foss-only
triadcheck check team.zip --game chess --include-code --config config.triadcheck.yaml --out report-one
triadcheck check saved-image.tar --game uno --out report-image
triadcheck check adapter_model.safetensors --game llm --weights-only --out report-weight
triadcheck references --submissions submissions --config config.triadcheck.yaml --out report-refs
triadcheck index known-weights.npz --game uno --id known-v1 --label "Known v1" --db private.sqlite3
triadcheck check candidate.npz --game uno --db private.sqlite3 --exclude-source known-v1 --out report-private
triadcheck run --submissions submissions --config config.triadcheck.yaml --reference-submissions known-submissions --out report-with-local-adapters
```

`--foss-only` filters by the corpus's verified source classification; licenses for public LLM
weights remain unverified. `--exclude-source` is repeatable. Private index source IDs are immutable:
use a new version ID for a new capture. The bundled database cannot be an index write target.
`--no-references` disables public-index checks; local full adapter references remain available.
Public and local reference matches have their own report section and CSV rows, alongside the
cross-team matrices and evidence. Original source text is not bundled for corpus matches;
those rows provide source URLs, pinned revisions, paths, licenses and exact metrics.

Weight matches distinguish complete file hashes, complete tensor multisets, raw PyTorch storage
buffers, partial overlaps and deterministic samples. Sampled ordinary model weights allow fitted
scale/noise and are always `review`, never full-tensor equality. Public LoRA factor/prefix samples
are not used as delta-similarity evidence. The refreshed full-reference index can supply bounded
unscaled product samples when registry base metadata matches; these remain partial, unscaled
review evidence. Complete gauge-invariant delta comparisons require local factors, supplied
by current teams or `--reference-submissions`. Config registry matching still
limits those comparisons to the same approved base. Public base hashes cannot waive event rules.

Batch layout also accepts `submissions/team/chess.zip`, `uno.tar`, `bluff.tar.gz` or `.tgz`.
Single-input `check` defaults to weights-only inspection; `--include-code` explicitly
enables source, admission, Git and static compliance stages. `run` explicitly selects
the complete batch workflow.
A folder and archive for the same team/track are ambiguous and rejected. Single-input `check`
accepts local folders, source ZIP/TAR, saved Docker/OCI images, and individual weights. Source
archives are materialized into a bounded disposable directory; paths, duplicate/case-colliding
entries, links and devices are rejected. Saved images resolve selected final roots, including
whiteouts, opaque directories, replacements and links within the captured image. No Docker build,
run, external link or download is performed. `--image-root /app/project` narrows image scope.
All captures include input SHA256 and scope metadata; Git provenance from archives is explicitly
incomplete. A standalone file does not cause inspection of neighboring files or prove admission.

Direct safetensors/GGUF files are streamed for reference comparison up to the configured 8 GiB
input cap. Disposable archive captures default to 512 MiB per file / 1 GiB selected content /
100,000 members; native source/tensor limits still apply. Raise organizer limits deliberately.
Unsupported/missing numerical analysis is visible, not a clean result. `--json` emits the report
JSON on stdout; progress stays on stderr. Successful reports return 0 regardless of evidence.

The legacy `chroma-guard` and `check_model.py` commands keep their original narrower interface
and compatibility semantics. The combined command and policy interpretation live in triadcheck.
See [merge review](MERGE_REVIEW.md) for the comparison and integration decisions.

The refreshed upstream numerical dtype/flatten/transpose identities and bounded product screening
remain available through the offline comparison core. Recognizable weight files inside Git
metadata and outside default saved-image roots are inspected; ordinary Git object data is ignored.
Model path objects from updated SDK manifests are supported. Human decisions remain null.
