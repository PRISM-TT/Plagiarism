# Model-weight comparison only — version 1.4.0

Updated 12 October 2026 to the organizer’s clarified responsibility: inspect pretrained/participant model weights for copying. Source code, infrastructure services and competition admission/runtime checks are handled by other services.

## Default behavior

`check` and `check-repo` now default to `weights_only`. Repository/source captures inspect the weights/, models/ and checkpoints/ folders and files listed in submission.json models. A model file or model-folder path can also be passed directly. Source-code fingerprints are not used to produce findings. Source-only reference rows remain in the index for legacy use but cannot create a weight-copy match. The Python API retains its old default for compatibility; use `Database.check(..., weights_only=True)` explicitly there.

Model comparison uses exact file hashes, full normalized tensor values where safely supported, raw PyTorch storage multisets, informative partial tensor/storage reuse and the existing sampled near-weight method. PyTorch data.pkl is architecture/object metadata: it is not treated as model-weight evidence. Shared low-entropy initialization buffers are not used alone as partial matches. Small supported numeric models also receive full-value comparison.

Unrelated Dockerfile/source content is not parsed for repository weight inspection. The manifest is read only to select declared model files and route the game’s reference index; it is not an admission audit. No hooks, imports, model pickle, dependency installation or build commands are executed. `--include-code` explicitly opts into the prior combined comparator.

## Verified outcomes

- Scratch-trained weights: no public match.
- GitHub architecture plus independently trained weights: no public match; copying architecture alone is outside this service’s scope.
- A fresh framework-trained model: no public match.
- Retained scratch-model values with changed code, names/order and compression: matched the registered original through same_tensor_values.
- Actual indexed UNO and Bluff checkpoint bytes: detected through file/storage hashes.
- Public numerical Bluff JSON models repacked with changed metadata: detected through full tensor values.
- Guide-shaped ZIP/TAR packages containing copied architecture but fresh weights: no model-weight match.
- The earlier Dubito image contained indexed public learning source, but no selected trained model weights. Its focused result is inconclusive with no weight match. The old six source matches are legacy code-reuse findings, not evidence of copied model weights.

141 tests passed, including 24 focused regressions. Those include source-ignore behavior, weight copying with changed code, file-extension changes, declared and missing model files, unsupported data, unsafe paths, source ZIP/TAR and final saved-image selection, small models, shared PyTorch metadata and zero-bias initialization controls. Source-only or opaque/unsupported selected model content cannot receive a clean no-match verdict.

The public database was unchanged. Full focused CLI measurements are in weights_only_validation.json; earlier code-based capability reports remain historical and are superseded for the default scope.

## Scope limits

The selected model locations and index determine coverage. Unindexed models, heavily retrained/quantized/distilled weights, unsupported serializers and model files outside selected locations may escape. Model files declared outside conventional folders are supported for repository captures. Current final-image selection covers conventional model folders and obvious model/weights filenames in selected image roots; arbitrary locations need explicit captures. No model files means inconclusive. Add earlier immutable team weights to a private index for cross-team comparison. A match is evidence for review, not proof of plagiarism; no match cannot certify originality.

Remote URL acquisition and all inspection resource limits from UNO_SUBMISSION_FORMAT.md remain applicable. Other services must validate the official submission contract and runtime behavior.

The add command also defaults to model-weight capture; no weights causes an explicit error rather than indexing only code. It retains --include-code solely for legacy capture workflows.

## Version 1.4.1 corpus correction

The later five-repository Bluff audit adds one published extensionless Keras checkpoint. The current database has 50 sources, 45 repositories and 390 distinct checkpoint payloads. HDF5 magic recognition covers missing/changed filename extensions. See BLUFF_CANDIDATE_REVIEW.md for validation and remaining embedded-coefficient coverage limits.

## Version 1.4.2: lightweight linear UNO policy

Added the publicly learned ten-weight JSON policy from CaffineDuck67/uno-ai-research. The current database has 51 sources, 46 repositories and 391 distinct checkpoint payloads. Linear-policy JSON numerical comparison supports finite weights/features arrays and float64 NPY exports, including changed filenames and metadata. See UNO_CANDIDATE_REVIEW.md for exact scope and limits.
