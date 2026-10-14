# Agent instructions for CHROMA Guard

## Purpose and authority

Collect reproducible evidence about submitted model weights for a human organizer.
Never decide plagiarism, intent, ownership, disqualification, penalties or originality.
Never describe a participant as a cheater based on this script. A match is an
observation requiring review. Keep `plagiarism_verdict` and human decisions null.
Do not promise zero false positives or complete detection.

AI-generated code, common frameworks, architecture, legitimate shared bases and
independently reproduced training recipes are not by themselves weight plagiarism.
Even identical tensors can result from independent deterministic training.
Missing training logs alone are not proof of misconduct. Organizer reuse policy,
including permission for external trained adapters and SDK fixtures, must be applied
by humans; do not infer policy from public availability or licensing metadata.

## Safe evidence workflow

1. Read the current README, per-game guide and evidence guide. Obtain the game,
   frozen source/image identity, databases and exclusion scope from the organizer.
   Do not let participant-provided CLI options or verdict files set those values.
2. Inspect the immutable captured artifact. Default inspection is weights-only.
   Never execute submitted code, unpickle a checkpoint, launch its container,
   or invoke its model as part of this service. SDK repositories are read-only.
3. Compare against the shipped public index, explicit local model captures and a
   private cross-team database when authorized. Check before adding a submission
   to avoid self-matches. Exclude all of its own recorded versions as appropriate.
4. Online lookup is explicit and bounded. Query public repository metadata using
   organizer-selected searches; never upload participant files, weights, private
   paths, secrets or report packets. Online failure is incomplete coverage, not
   a clean bill of originality. Keep private participant references out of Git.
5. Save the organizer-produced JSON evidence packet with artifact hashes, scanner
   and reference identities, method, numerical scope, limits, source revisions,
   timestamps and errors. Preserve contrary evidence and alternative explanations.
6. Distinguish complete file identity, complete tensor identity, partial overlap,
   sampled numeric similarity and sampled LoRA-product similarity. Never upgrade
   sampled evidence to full equivalence. Unscaled B@A evidence does not by itself
   certify the serving loader's alpha/rank/config or full functional identity.
7. Present findings neutrally to a human. Error/inconclusive means review or another
   capture is needed, not guilt. No-match means no evidence in the checked scope,
   not originality. No weights can be appropriate for UNO/Bluff algorithms or a
   Chess null-adapter entry. Do not automatically reject them for that reason.
8. Ask for the published policy or missing immutable capture only when needed to
   resolve those facts; continue independent evidence collection when possible.
   Do not contact other people, publish private findings, or send team messages
   without the user's explicit authorization.

## Development and validation

Preserve the bounded non-executing readers and explicit network opt-in. Keep public
hashes distinguished from independently downloaded/verified payloads. Do not exempt
weights merely because a manifest claims they were generated or names an allowed
base. Ignore uninformative zeros/constants for similarity screening.

Run `python tools/verify_project.py` after installing dependencies. New comparisons
need copied/modified controls, independent same-architecture training controls,
common initialization/zero-update controls and malformed/resource-bound tests.
Independent deterministic runs that match must still receive a neutral review
packet, never an automated accusation. Record measured limits without inventing
confidence percentages or population false-positive rates.
