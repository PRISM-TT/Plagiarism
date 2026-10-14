from __future__ import annotations

import argparse
import contextlib
import json
import os
import sqlite3
import sys
import tarfile
import zipfile
from pathlib import Path

from . import __version__, adapters, code, intake, provenance, references, reporting, scan, weights
from .reference_database import Database
from .core import (
    DEFAULTS,
    SKIP_DIRS,
    Report,
    files,
    inside,
    load_config,
    merge,
    read_json,
    source_file,
)


def flags(command, config_required=True):
    command.add_argument("--config", type=Path, required=config_required)
    command.add_argument("--baseline", type=Path, action="append", default=[])
    command.add_argument(
        "--out",
        type=Path,
        required=config_required,
        default=Path("triadcheck-report") if not config_required else None,
    )
    command.add_argument("--workers", type=int)
    command.add_argument(
        "--db", type=Path, help="Offline reference DB (defaults to bundled corpus)"
    )
    command.add_argument("--no-references", action="store_true")
    command.add_argument("--foss-only", action="store_true")
    command.add_argument("--exclude-source", action="append", default=[])
    command.add_argument(
        "--reference-submissions",
        type=Path,
        action="append",
        default=[],
        help="Local full adapter references in team/track layout",
    )
    command.add_argument("--json", action="store_true", help="Print the report JSON to stdout")


def parser():
    result = argparse.ArgumentParser(
        prog="triadcheck",
        description="Offline Triad Tactics evidence for human review; never auto-disqualifies.",
    )
    result.add_argument("--version", action="version", version=__version__)
    commands = result.add_subparsers(dest="command", required=True)
    for name in ("run", "adapters", "code", "git", "scan", "weights", "references"):
        command = commands.add_parser(name)
        command.add_argument("--submissions", type=Path, required=True)
        flags(command)
    check = commands.add_parser(
        "check", help="Inspect one folder, ZIP/TAR, saved Docker/OCI image or weight file"
    )
    check.add_argument("input", type=Path)
    check.add_argument("--game", choices=["uno", "bluff", "chess", "llm"], required=True)
    check.add_argument("--team", default="submission")
    check.add_argument("--image-root", action="append")
    scope = check.add_mutually_exclusive_group()
    scope.add_argument("--weights-only", action="store_true", dest="weights_only")
    scope.add_argument(
        "--include-code",
        action="store_false",
        dest="weights_only",
        help="Also inspect source, adapter admission, Git and static Chess patterns",
    )
    check.set_defaults(weights_only=True)
    flags(check, config_required=False)
    for name in ("catalog", "reference-stats"):
        command = commands.add_parser(name)
        command.add_argument("--db", type=Path, default=references.DEFAULT_DB)
        command.add_argument("--game", choices=["uno", "bluff", "chess", "llm"])
        command.add_argument("--foss-only", action="store_true")
    index = commands.add_parser(
        "index", help="Add an immutable local capture to a private offline DB"
    )
    index.add_argument("input", type=Path)
    index.add_argument("--db", type=Path, required=True)
    index.add_argument("--game", choices=["uno", "bluff", "chess", "llm"], required=True)
    index.add_argument("--id", required=True)
    index.add_argument("--label", required=True)
    index.add_argument("--url", default="")
    index.add_argument("--license", default="unknown")
    index.add_argument("--include-code", action="store_true")
    return result


def database_command(args):
    if args.command == "index":
        if args.db.resolve() == references.DEFAULT_DB.resolve():
            raise ValueError("Bundled corpus is read-only; choose a private --db path")
        if not args.id or len(args.id) > 256 or not args.label:
            raise ValueError("Index source ID and label must be nonempty and bounded")
        with intake.single(
            args.input, args.id, args.game, merge(DEFAULTS, {}), args.db.resolve().parent
        ) as entry:
            fps = []
            declarations = references.declared(entry)
            for file in (
                [entry.only_file]
                if entry.only_file
                else files(entry.root, DEFAULTS, artifacts=True)
            ):
                weight = references.is_weight(file, entry.root, declarations) or bool(
                    entry.only_file and not source_file(file)
                )
                if weight or args.include_code and source_file(file):
                    fps.extend(
                        references.fingerprints(
                            file, file.relative_to(entry.root).as_posix(), weight
                        )
                    )
            if not fps:
                raise ValueError("No inspectable weights/source found for private reference")
            db = Database(args.db, write=True)
            try:
                if db.conn.execute("SELECT 1 FROM sources WHERE id=?", (args.id,)).fetchone():
                    raise ValueError("Reference source IDs are immutable; use a new version ID")
                count = db.add(
                    fps,
                    {
                        "id": args.id,
                        "game": args.game,
                        "label": args.label,
                        "url": args.url,
                        "license": args.license,
                        "category": "local_reference",
                        "details": {"capture": entry.capture, "offline": True},
                    },
                )
            finally:
                db.close()
        return {
            "status": "indexed",
            "source_id": args.id,
            "artifacts": count,
            "plagiarism_verdict": None,
        }
    db = Database(args.db)
    try:
        if args.command == "reference-stats":
            return {
                "database": db.stats(args.game, args.foss_only),
                "llm_coverage": db.llm_coverage(args.foss_only),
            }
        rows = [dict(row) for row in db.conn.execute("SELECT * FROM sources ORDER BY game,id")]
        rows = [
            row
            for row in rows
            if (not args.game or row["game"] in {args.game, "llm"})
            and (not args.foss_only or row["category"] == "foss_reference")
        ]
        return {"sources": rows}
    finally:
        db.close()


def analyze(entries, cfg, report, args, baselines, local_entries):
    for entry in entries:
        if entry.capture:
            report.metadata.setdefault("captures", []).append(
                {"team": entry.team, "track": entry.track, **entry.capture}
            )
            for warning in entry.capture.get("image", {}).get("warnings", []):
                report.add(
                    entry,
                    "intake",
                    "review",
                    "Image capture incomplete/limited",
                    {"warning": warning},
                )
        manifest = entry.manifest or entry.root / "submission.json"
        if (
            not entry.only_file
            and manifest.is_file()
            and inside(entry.root, manifest)
            and not manifest.is_symlink()
        ):
            try:
                data = read_json(manifest)
                declared_game = {
                    "triad-uno-v1": "uno",
                    "triad-bluff-v1": "bluff",
                    "triad-chess-v1": "chess",
                    "chess": "chess",
                }.get(data.get("game"))
                if str(data.get("protocol", "")).startswith("chess."):
                    declared_game = "chess"
                if (
                    declared_game
                    and declared_game != entry.track
                    and not (entry.track == "llm" and declared_game == "chess")
                ):
                    report.add(
                        entry,
                        "inventory",
                        "high",
                        "Manifest game differs from scan scope",
                        {"manifest_game": declared_game, "track": entry.track},
                        rule="SUBMISSION-GAME",
                    )
            except Exception as exc:
                report.error(entry, "inventory", exc)
        for parent, directories, names in (
            [] if entry.only_file else os.walk(entry.root, followlinks=False)
        ):
            for name in sorted(directories + names):
                path = Path(parent) / name
                if path.is_symlink() or not inside(entry.root, path):
                    report.add(
                        entry,
                        "inventory",
                        "review",
                        "Linked path excluded; analysis incomplete for this path",
                        {"file": path.relative_to(entry.root).as_posix()},
                        proves="This linked/out-of-root path was not followed.",
                        does_not_prove="Linked content and compliance are unknown.",
                    )
            directories[:] = sorted(
                name
                for name in directories
                if name not in SKIP_DIRS
                and not (Path(parent) / name).is_symlink()
                and inside(entry.root, Path(parent) / name)
            )
    single_file = [
        entry for entry in entries if entry.capture and entry.capture["kind"] == "single_file"
    ]
    full_entries = [entry for entry in entries if entry not in single_file]
    for entry in single_file:
        report.add(
            entry,
            "inventory",
            "info",
            "Single-file scope; harness, manifest and Git admission unverified",
            {"origin": entry.origin},
            proves="Only the supplied file was captured and inspected.",
            does_not_prove="This file does not establish full submission compliance or provenance.",
        )
    stages = {
        "adapters": lambda: adapters.run(full_entries, cfg, report),
        "code": lambda: code.run(full_entries, cfg, report, args.baseline),
        "git": lambda: provenance.run(full_entries, cfg, report, baselines),
        "scan": lambda: scan.run(full_entries, cfg, report, baselines),
        "weights": lambda: weights.run(entries, cfg, report),
        "references": lambda: references.run(
            entries, cfg, report, baselines, args.db, local_entries
        ),
    }
    selected = list(stages) if args.command in {"run", "check"} else [args.command]
    if args.command == "check" and args.weights_only:
        selected = ["weights", "references"]
    for stage in selected:
        print(f"triadcheck: {stage}", file=sys.stderr)
        try:
            stages[stage]()
        except Exception as exc:
            for entry in entries:
                report.error(entry, stage, exc)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in {"index", "catalog", "reference-stats"}:
            print(
                json.dumps(
                    reporting.clean(database_command(args)),
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return 0
        cfg = load_config(args.config) if args.config else merge(DEFAULTS, {})
        if args.workers is not None:
            if args.workers < 1:
                raise ValueError("--workers must be positive")
            cfg["code"]["workers"] = args.workers
        if args.no_references:
            cfg["references"]["enabled"] = False
        if args.foss_only:
            cfg["references"]["foss_only"] = True
        cfg["references"]["exclude_sources"] = sorted(
            set(cfg["references"]["exclude_sources"] + args.exclude_source)
        )
        if args.command == "check" and args.weights_only:
            cfg["references"]["include_code"] = False
        for baseline in args.baseline:
            if not baseline.exists():
                raise ValueError(f"Baseline not found: {baseline}")
        source = args.input if args.command == "check" else args.submissions
        root = source.resolve()
        if args.command != "check" and not root.is_dir():
            raise ValueError(f"Submissions directory does not exist: {root}")
        if root.is_dir() and args.out.resolve().is_relative_to(root):
            raise ValueError("Report output must be outside submissions")
        report = Report(
            metadata={
                "version": __version__,
                "command": args.command,
                "config": cfg,
                "baseline_count": len(args.baseline),
                "limitations": [
                    "Static offline analysis; no submitted code, Docker build, or online acquisition executed.",
                    "Dates are forgeable; similarity is not proof.",
                ],
            }
        )
        baselines = code.baseline_sources(args.baseline, cfg)
        if not args.baseline and args.command in {"run", "code", "check"}:
            report.metadata["limitations"].append(
                "No full SDK baseline supplied; cross-team common subtraction and indexed exact starter hashes remain available."
            )
        manager = (
            intake.single(
                root, args.team, args.game, cfg, args.out.resolve().parent, args.image_root
            )
            if args.command == "check"
            else intake.entries(root, report, cfg, args.out.resolve().parent)
        )
        with contextlib.ExitStack() as stack:
            captured = stack.enter_context(manager)
            entries = [captured] if args.command == "check" else captured
            if args.command == "check":
                report.teams[args.team] = {"tracks": [args.game], "validation": "not scanned"}
            if not entries and not report.findings:
                raise ValueError("No team/{uno,bluff,chess} folders or track archives found")
            local_entries = []
            for path in args.reference_submissions:
                local_entries.extend(
                    stack.enter_context(
                        intake.entries(path.resolve(), Report(), cfg, args.out.resolve().parent)
                    )
                )
            analyze(entries, cfg, report, args, baselines, local_entries)
        reporting.write(report, args.out, cfg)
        if args.json:
            print((args.out / "findings.json").read_text(encoding="utf-8"), end="")
        else:
            flagged = sum(finding["severity"] != "info" for finding in report.findings)
            print(
                f"Wrote {args.out.resolve()}: {len(entries)} entries, {len(report.pairs)} pairs, {len(report.reference_matches)} reference records, {flagged} review/high findings. Human review only."
            )
        return 0
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        sqlite3.Error,
        tarfile.TarError,
        zipfile.BadZipFile,
    ) as exc:
        print(f"triadcheck: configuration/input error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
