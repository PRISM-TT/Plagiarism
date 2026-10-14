from __future__ import annotations

import hashlib
import os
import subprocess
from collections import defaultdict

from .core import WEIGHT_EXTS, Entry, Report, utc_time


def git(entry: Entry, cfg: dict, *args) -> str:
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    # Repository fsmonitor hooks must not run on untrusted submissions.
    process = subprocess.run(
        [
            "git",
            "--no-pager",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.quotePath=false",
            "-c",
            "diff.external=",
            "-C",
            str(entry.root),
            *args,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=cfg["git"]["timeout"],
        env=env,
    )
    if process.returncode:
        raise ValueError(process.stderr.strip()[:1000] or "git command failed")
    return process.stdout


def run(entries: list[Entry], cfg: dict, report: Report, baselines=()):
    blobs, trees = defaultdict(list), defaultdict(list)
    baseline_blobs = set()
    for source in baselines:
        data = source.text.encode("utf-8")
        baseline_blobs.add(hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest())
    start, end = utc_time(cfg["window"]["start"]), utc_time(cfg["window"]["end"])
    for entry in entries:
        if entry.capture:
            report.add(
                entry,
                "git",
                "review",
                "Git provenance incomplete for captured archive/file",
                {"origin": entry.origin, "capture_sha256": entry.capture["sha256"]},
                proves="The scanned capture has the recorded file hash; no live Git object graph was analyzed.",
                does_not_prove="An archive cannot establish commit history or creation time; embedded Git dates can be forged.",
            )
            continue
        try:
            # Do not accidentally inspect the parent repository of an unversioned entry.
            root = git(entry, cfg, "rev-parse", "--show-toplevel").strip()
            if entry.root.resolve() != type(entry.root)(root).resolve():
                raise ValueError("Entry is not an independent Git repository")
            raw = git(entry, cfg, "log", "--all", "--format=%H%x09%aI%x09%cI%x09%T%x09%P")
            commits = []
            for line in raw.splitlines():
                commit, author, committer, tree, parents = line.split("\t", 4)
                ad, cd = utc_time(author), utc_time(committer)
                record = {
                    "commit": commit,
                    "author_date": author,
                    "committer_date": committer,
                    "tree": tree,
                }
                commits.append(record)
                trees[tree].append((entry, commit))
                reasons = []
                if ad < start or cd < start:
                    reasons.append("before development window")
                if ad > end or cd > end:
                    reasons.append("after freeze")
                mismatch = abs((ad - cd).total_seconds())
                if mismatch > cfg["git"]["date_mismatch_seconds"]:
                    reasons.append("author/committer date mismatch")
                if reasons:
                    report.add(
                        entry,
                        "git",
                        "review",
                        "Commit date flags",
                        {**record, "reasons": reasons, "date_difference_seconds": mismatch},
                        proves="The commit records these dates, relative to the configured UTC window.",
                        does_not_prove="Git dates can be forged; timestamps cannot prove when work was performed.",
                    )
                if not parents:
                    numstat = git(
                        entry,
                        cfg,
                        "show",
                        "--root",
                        "--format=",
                        "--numstat",
                        "--no-ext-diff",
                        "--no-textconv",
                        commit,
                    )
                    lines, count = 0, 0
                    for row in numstat.splitlines():
                        fields = row.split("\t")
                        if len(fields) >= 3:
                            count += 1
                            lines += int(fields[0]) if fields[0].isdigit() else 0
                    if lines >= cfg["git"]["huge_initial_lines"]:
                        report.add(
                            entry,
                            "git",
                            "review",
                            "Single huge initial commit",
                            {"commit": commit, "added_lines": lines, "files": count},
                            does_not_prove="A bulk initial commit can be legitimate; git history and dates can be forged.",
                        )
                # Git tree enumeration reads object IDs only; no checkout, filters, or hooks.
                for item in git(entry, cfg, "ls-tree", "-r", "-z", commit).split("\0"):
                    if not item or "\t" not in item:
                        continue
                    desc, filename = item.split("\t", 1)
                    mode, kind, blob = desc.split()
                    if kind == "blob" and mode != "120000":
                        blobs[blob].append((entry, filename, commit))
            last = {}
            for filename in (
                "assets/adapter/adapter_model.safetensors",
                "assets/adapter/adapter_config.json",
                "submission.json",
            ):
                last[filename] = (
                    git(
                        entry, cfg, "log", "-1", "--format=%H%x09%aI%x09%cI", "--", filename
                    ).strip()
                    or None
                )
            report.add(
                entry,
                "git",
                "info",
                "History inventory and last-touch commits",
                {"commits": len(commits), "last_touched": last},
                does_not_prove="Git dates can be forged and last-touch commits do not prove training or creation time.",
            )
            additions = git(
                entry,
                cfg,
                "log",
                "--all",
                "--diff-filter=A",
                "--format=TRIADCHECK:%H%x09%aI%x09%cI",
                "--name-only",
            )
            current = None
            for line in additions.splitlines():
                if line.startswith("TRIADCHECK:"):
                    commit, author, committer = line[len("TRIADCHECK:") :].split("\t")
                    current = {"commit": commit, "author_date": author, "committer_date": committer}
                elif line and current and type(entry.root)(line).suffix.lower() in WEIGHT_EXTS:
                    if (
                        utc_time(current["author_date"]) < start
                        or utc_time(current["committer_date"]) < start
                    ):
                        report.add(
                            entry,
                            "git",
                            "review",
                            "Weights/adapter first added in a pre-window commit",
                            {**current, "file": line},
                            does_not_prove="Git dates can be forged and re-additions/rewritten history cannot establish actual creation time.",
                        )
        except Exception as exc:
            report.error(entry, "git", exc)
    for kind, inventory in (("blob", blobs), ("tree", trees)):
        for value, occurrences in sorted(inventory.items()):
            teams = {x[0].team for x in occurrences}
            if len(teams) < 2:
                continue
            if kind == "blob" and (
                value in baseline_blobs or len(teams) > cfg["code"]["common_teams"]
            ):
                continue
            dedup = {}
            for item in occurrences:
                dedup.setdefault((item[0].team, item[0].track), item)
            evidence = {
                "object_type": kind,
                "hash": value,
                "occurrences": [
                    {
                        "team": item[0].team,
                        "track": item[0].track,
                        "file": item[1] if kind == "blob" else None,
                        "commit": item[2] if kind == "blob" else item[1],
                    }
                    for item in dedup.values()
                ],
            }
            for entry, *_ in dedup.values():
                report.add(
                    entry,
                    "git",
                    "review",
                    f"Identical Git {kind} shared across teams",
                    evidence,
                    proves=f"The repositories contain the same Git {kind} object identifier.",
                    does_not_prove="Shared SDK material, public sources or common ancestry can explain shared objects. Git dates can be forged; this does not prove plagiarism.",
                )
