# Dubito detection correction — 10 October 2026

Version 1.2.1 missed the submitted Dubito image. Two independent failures caused the miss: isBre/Dubito was absent from the curated public corpus, and default Docker inspection used only `/app/bluffSDK-main`, leaving the public project in `/app/Dubito-main` outside inspection. The dataset-size warning was a separate limitation, not the cause of missing source-copy evidence.

Version 1.2.2 includes independently acquired GitHub learning source at revision 88e29081ee635abdf59135d26756451238658939, with pinned archive and asset hashes. The participant TAR was never added to the reference database. Default roots include the working directory plus `/app`, `/models` and `/weights`; explicit roots remain available.

The unchanged submitted TAR SHA-256 is 5aeb366a6f2cf56194a1d3448864827555bdf8ecd69fb90e82d4abb884eb7c3d. Its default CLI check now returns exit 10 / `review_required`, six exact public source matches, in about 2.2 seconds including startup. Matches include `rl/bot.py`, `rl/env.py`, `rl/train.py`, `rl/evaluate.py`, `machine_learning/dataset.py` and `machine_learning/generate_dataset.py`.

Failure isolation confirms both fixes are needed: the old database with the corrected scope has no matches; the corrected database with the old SDK-only root has no matches; both fixes detect the public code. Identifier-renamed real public bot source also matches. Ninety-seven functional/adversarial tests pass, including four new scope regressions, and a complete fresh 49-source rebuild matches every logical database row. Checking leaves the database unchanged and never executes the container or source.

These are source reuse findings, not trained-weight equivalence or an automatic plagiarism verdict. The 47.8 MB dataset.csv is training data and is not counted as a reference checkpoint; its numerical-inspection warning remains. The earlier prominent-search audit did not guarantee broad completeness. A curated offline index can miss other public repositories.

Machine-readable evidence: `dubito_validation.json`. The organizer's corrected check report is saved beside the bundle as `dubito_bluff_report_fixed.json`.
