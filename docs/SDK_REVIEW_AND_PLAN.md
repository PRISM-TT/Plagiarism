> Historical integration review. Version 1.5.0 adds Chess/LLM weight comparison; the older corpus-restriction statements below are superseded. See [current Chess guide](CHESS.md). The reviewed SDK sources remain read-only.

# SDK review and organizer integration plan

Reviewed 8 October 2026. Chess repository and UNO/Bluff ZIP originals were only read. No SDK commits, pushes or source edits were made. No participant policy or SDK game code was executed.

## Inspected identities

| SDK | Identity |
| --- | --- |
| Chess | [PRISM-TT/chessSDK](https://github.com/PRISM-TT/chessSDK), branch codex/chess-participant-sdk, commit fe2cf45173afee9f3d0c78dbb9bfdf35bb2efdf9; research clone has no checkout. |
| UNO | unoSDK-master.zip, SHA-256 774e53233a2d37eb7ef22f44835a37b25a8cd7bc6335a658544f6fba7bb251c7; local evaluator revision 78c29dd79f9e52c6c2c24c0e8339af585d046103. |
| Bluff | bluffSDK-main.zip, SHA-256 011764fe3c5705d5c0586e656045f360f4471db547302a44ced11577e783717a; local evaluator revision b9222e2c5d3e542a7bfa2fbdf97c17e0addb2337. |

ZIP hashes identify downloads; vendor revisions identify components, not entire SDK revisions. The bundled sdk_starters.json records 37 UNO and 27 Bluff source hashes. Only byte-identical source for the selected game is exempt. Trained weights and whole directories are never exempt. Edited source may share legitimate boilerplate and requires review. Neither SDK contains a trained policy. UNO's fixed random projection example and Bluff's torch_agent.py filename do not establish trained models.

## Intake clarification and original SDK contracts

The organizer explicitly clarified that participants submit **saved Docker image (.tar) files for both UNO and Bluff**. The checker accepts those files directly. The table below describes the inspected SDK documentation; its original submission-identity entries do not override the organizer's current intake clarification.

| Aspect | UNO | Bluff |
| --- | --- | --- |
| Submission identity | Repo URL + full 40-character commit, clean captured tree; built image digest recorded. | Linux/amd64 repository@sha256 image; tags rejected. |
| Entrypoint | src/agent.py; strategy select_action(observation, agent_state). | src/agent.py; adapter run_agent(select_action, on_initialize=...). |
| Manifest | game triad-uno-v1, protocol 1.0, execution/language/argv, models list. | game triad-bluff-v1, protocol/compute; runtime reads image labels and ENTRYPOINT. |
| Weights | Bundle weights/ and list each file in models; no runtime downloads. | Bundle models/ into image; load once at initialize. |
| Actions | Current request's legal action_id. | Semantic place(card_refs, claimed_rank), challenge, accept. |
| Visibility | Filtered hand/public history/counts/legal actions/phases; no hidden deck/RNG. | Filtered hand/claim/public and private history/action spec; no hidden truth/deck/RNG. |
| Configuration | UNO engine rules and phase-specific draw/challenge restrictions. | Initialize/config: 4–8 players, 1–8 decks, rewards/max turns; at most four placed cards. |

Both use initialize/ready, act/action, game_over/done with newline JSON and reserve stdout for protocol. Both evaluate offline. Published defaults include 60-second startup, 5-second decision, 4 MiB protocol lines and 1 MiB checkpoint state. These are gameplay constraints, not scanner settings. Bluff specifies runtime-v2 resource labels, USER 10000:10000 and a read-only isolated runtime. SDK compatibility testing does not establish originality.

UNO archive sources: README, docs/submission.md, protocol docs, strategy, manifest, vendor records, examples and evaluator. Bluff: docs/submission.md, docs/docker-submission.md, protocol/strategy/adapter, model README, examples and vendor records. Retain archive identities with organizer records.

## Implemented checker integration

1. Inspect the submitted saved-image TAR directly without loading participant code or pickle metadata. Invoke `python check_model.py team.tar --game uno` (or bluff) as a separate intake process. Individual models, ZIPs and directories are also supported.
2. Recognize selected final-image submission manifests, root directory manifests and root/single-wrapper ZIP manifests. Reject recognized Chess manifests and known UNO/Bluff game mismatches. Return manifest scope metadata; organizer admission remains separate. UNO models: [] warns that ML compliance is unestablished.
3. Exempt exact supplied source hashes and report each exemption. Edited source and all weights remain inspected. No arbitrary vendor/model-directory ignores.
4. Return evidence/coverage/uncertainties. Add participant captures to a private database for cross-team comparison while excluding self-matches.

## Organizer deployment sequence

1. **Capture the exact submission.** Retain the original saved-image TAR for each game. Scan that file and record its archive SHA-256, checker version and selected image roots. The archive hash identifies the received bytes; retain any separately verified registry digest or source revision as additional organizer provenance. Check declared weights and resolve LFS upstream; this checker flags pointers without downloading them.
2. **Inspect final image files.** The script reads Docker-save or OCI metadata and merges layers, applying file replacement, deletion whiteouts and opaque directories. It scans visible application source/weights under `WorkingDir` (or `/app`, `/models`, `/weights`), with internal link resolution. Set explicit roots when policies live elsewhere, or `/` for complete bounded filesystem coverage. Inspect returned uninspected-file counts. It neither extracts files onto the host nor builds/runs containers. Multi-image/platform ambiguity and unsupported compression fail explicitly. Registry pulling remains outside this script.
3. **Compare before runtime.** Use curated public and private participant indexes. Save checker version, database hash, scope, capture identity and JSON. Keep incomplete cases pending review. Do not print into game stdout or consume game decision time.
4. **Review provenance.** Assess matches against declarations, permitted code/models, shared initializations and training history. UNO requests adapted-code/pretrained-model attribution. The PDF bans plagiarism and LLM use for UNO/Bluff but does not settle every reuse case. Flags cannot automatically disqualify a team.
5. **Run official admission separately.** Validate manifest/image labels, weights presence, startup, actions, restarts, isolation and resources with organizer tooling. Static inspection does not prove ML-backed moves or game compatibility.

## Behavioral extension plan

Game interfaces are now known. A future isolated evaluator should obtain organizer-selected **filtered** observations from the supplied engines and invoke agents through their normal lifecycle. UNO IDs are ephemeral: compare accompanying legal-action semantics, not IDs from unrelated requests. Bluff compares structured actions while resolving current card refs to visible meaning. Vary Bluff players/decks using real config and UNO phases using engine-valid states. Use held-out states, repeated trials, distribution statistics and independent-agent controls. Legal fallbacks and common moves can agree without copying.

This extension is not implemented. Executing submissions requires organizer-controlled containers and calibrated behavioral-evidence policy. Static numerical sampling is not behavioral comparison.

## Chess scope and rulebook difference

Chess README describes a development starter. Its manifest uses protocol, model_id, optional adapter and harness_config. Frozen approved base weights are served by the organizer; shared base IDs/weights are expected. Inference-evidence checks validate move provenance, not originality. A future Chess checker needs a separate adapter/harness corpus and approved-base registry. Chess remains outside this UNO/Bluff database.

CHROMA PDF pages 3–5 prohibit external Chess algorithms/search/rule-based selection and describe fine-tuning an approved LLM. SDK development rules permit tactical planning/search with final approved-LLM selection and make adapters optional. Organizers must resolve that material difference in final rules; no precedence is inferred here.

Pinned Chess sources: [README](https://github.com/PRISM-TT/chessSDK/blob/fe2cf45173afee9f3d0c78dbb9bfdf35bb2efdf9/README.md), [manifest](https://github.com/PRISM-TT/chessSDK/blob/fe2cf45173afee9f3d0c78dbb9bfdf35bb2efdf9/submission.json), [capture](https://github.com/PRISM-TT/chessSDK/blob/fe2cf45173afee9f3d0c78dbb9bfdf35bb2efdf9/docs/docker.md), [inference](https://github.com/PRISM-TT/chessSDK/blob/fe2cf45173afee9f3d0c78dbb9bfdf35bb2efdf9/docs/inference.md), [development rules](https://github.com/PRISM-TT/chessSDK/blob/fe2cf45173afee9f3d0c78dbb9bfdf35bb2efdf9/rules/RULES.md).

## 12 October 2026 UNO guide update

The current UNO submission guide in Downloads specifies repository URL plus immutable full commit SHA. This supersedes saved-image TAR as the initial UNO participant intake in the earlier session clarification. CHROMA Guard 1.3.0 now accepts public URL+SHA through check-repo, organizer source ZIP/TAR and captured checkout directories. Final-image inspection remains complementary after packaging/build. See UNO_SUBMISSION_FORMAT.md for validation evidence and bounded-capacity/private-repository limitations. Chess remains read-only/outside the corpus; Bluff image support is retained.
