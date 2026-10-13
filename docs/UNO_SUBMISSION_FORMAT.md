# Updated UNO submission format compatibility

Reviewed 12 October 2026 against the organizer-provided Downloads/UNOsubmission.md (SHA-256 e9aba70e18834414be0dcdc6c700bad798e4b1f9c02d795558d3d5e225452b8d).

The guide asks participants for their repository URL and the full 40-character commit SHA. Organizers capture that revision, verify their manifest/required files, package the tree without .git, build and validate the agent, and retain the final image digest. The checker is the static reuse-evidence stage of this pipeline; it does not replace admission or gameplay validation.

## Supported intake

| Input | Support in 1.3.0 | Scope |
| --- | --- | --- |
| Public GitHub HTTPS repository URL + full SHA | New check-repo command | GitHub commit-resolution verification, captured source ZIP and archive SHA-256 |
| Organizer-captured checkout directory | Supported | Source/weights inspection; .git ignored; organizer verifies HEAD and clean tree |
| Organizer-packaged ZIP, root or one wrapper directory | Supported | Source/weights plus recognized root submission.json and static Dockerfile |
| Organizer-packaged TAR/TAR.GZ/TGZ, root or one wrapper directory | Newly recognized as source archive | SDK root manifest scope check; bounded source/weights scan; no extraction/build |
| Final Docker-save or OCI TAR | Existing support retained | Final selected filesystem after layer merge; code/weights comparison |
| Private repository URL | Remote command does not authenticate | Organizer captures the revision and supplies its local directory/archive |
| Submission guide Markdown by itself | Not an agent/model capture | Documentation describes input; it is not checked as model evidence |

## Commands

```powershell
python check_model.py check-repo https://github.com/TEAM/uno-agent --commit FULL_40_CHARACTER_SHA --game uno
python check_model.py "C:\captured\uno-checkout" --game uno
python check_model.py "C:\captured\uno-source.zip" --game uno
python check_model.py "C:\captured\uno-source.tar.gz" --game uno
python check_model.py "C:\captured\uno-built-image.tar" --game uno
```

Replace the placeholder with exactly 40 hexadecimal characters. The remote command rejects branch names, short SHAs, credential-bearing URLs and non-GitHub URLs. It explicitly uses the network; local checks remain offline. No checkout, hook, dependency install, Dockerfile instruction, participant import or gameplay is executed by this inspection command. JSON output and exit codes remain 0/no match in index, 10/review required, 20/inconclusive, and 2/error. A source match is evidence for organizer review, not an automatic plagiarism verdict.

A recognized source TAR carries the SDK game manifest at the root or in one enclosing directory. Unsafe paths, duplicate entries, links/special files, mismatched games and resource-limit violations fail closed. .git metadata is ignored. For a source TAR, --image-root and --context are rejected; use those options only for the final image or a Dockerfile build context. The add command also understands source TARs for private cross-team reference capture.

The guide's submission.json fields and declared model list are read for scope/evidence reporting. This is not full validation of entrypoint shape/existence, execution mode, language, every required root file or provenance completeness. The organizer pipeline must validate those fields and its authenticated ownership independently.

## Tests and actual verification

117 functional/adversarial tests passed, including 20 new intake regressions. Root/wrapped/gzip source TARs, source game mismatch, traversal, duplicates, links, .git exclusion, cross-team additions and unchanged Docker-save behavior were tested. URL+SHA tests cover full-SHA normalization, rejected URLs/branches/short SHAs, resolved-SHA mismatch, non-ZIP responses, size limits and JSON CLI evidence. Build sentinel files were never created.

A guide-shaped fixture with all required root files, src/, declared weights/ and an indexed public architecture was checked as a local directory, wrapped ZIP and wrapped TAR.GZ. Each detected the copied code and recognized the same UNO manifest/model declaration. These are format fixtures, not playable SDK agents. A live check against public dsbarik/UNO-RL-Project- commit 15932ff7ef03a3e9a628d44b0cf2f76698519967 verified the requested SHA and produced review evidence. That public repository is a detection reference, not claimed to pass the competition's required-file admission rules.

The public fingerprint database stayed unchanged. Detailed measurements and reports are in uno_submission_format_validation.json and outputs/uno_submission_format_validation/.

## Material limits

- Remote acquisition handles public GitHub HTTPS URLs only. API limits or private visibility can fail the fetch; use an organizer capture in that case.
- Remote/ZIP and individual files are capped at 512 MiB; cumulative selected/expanded payload is capped at 1 GiB, with 5,000 fingerprints. Source TAR metadata/layer-independent outer limits also apply. The guide permits 2 GiB compressed uploads, so not every maximum-sized accepted upload fits this inspector. Limit failures are reported explicitly.
- Public source archives may contain LFS pointers or omit submodule content. Those are not automatically fetched. Runtime/build-generated weights are not available to a source-only scan. Inspect the final immutable saved image too.
- Static source inspection may include files excluded by .dockerignore or unused by the final image. A source match may therefore need runtime-relevance review.
- Docker admission, handshake, game fixtures, restarts, CPU/RAM/GPU/VRAM limits, ownership and final-version freezing remain the organizer pipeline's responsibility. This checker does not implement those rules.

## Superseding scope clarification: weights only

Version 1.4.0 defaults to model-weight inspection. The earlier source-copy fixture findings in this document describe the combined 1.3.0 comparator and no longer trigger the default weight result if the weights are fresh. URL/SHA and archive intake remain supported; other services handle contract/runtime validation. See WEIGHTS_ONLY.md.
