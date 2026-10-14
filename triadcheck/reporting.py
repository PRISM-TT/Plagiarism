from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path

from .core import Report

CAVEAT = "Evidence for human review only. Never auto-disqualify. Similarity does not prove copying; Git dates can be forged."


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def team_rows(report):
    result = []
    for team, info in sorted(report.teams.items()):
        row = {"team": team, "validation": info.get("validation", "not scanned")}
        for kind in ("adapter", "code"):
            pairs = [
                p
                for p in report.pairs
                if p["kind"] == kind and team in {p["team1"], p["team2"]} and p["score"] is not None
            ]
            best = max(pairs, key=lambda p: p["score"]) if pairs else None
            row[kind] = (
                f"{best['score']:.4f} ({best['team2'] if best['team1'] == team else best['team1']})"
                if best
                else "—"
            )
        row["compliance"] = sum(
            f["team"] == team and f["module"] == "compliance" and f["severity"] != "info"
            for f in report.findings
        )
        row["git"] = sum(
            f["team"] == team and f["module"] == "git" and f["severity"] != "info"
            for f in report.findings
        )
        row["incomplete"] = sum(
            f["team"] == team and "incomplete" in f["message"].lower() for f in report.findings
        )
        row["references"] = sum(match["team"] == team for match in report.reference_matches)
        result.append(row)
    return result


def ranked(report):
    return sorted(
        (p for p in report.pairs if p.get("severity") != "info"),
        key=lambda p: (-(p.get("score") or 0), p["kind"], p["team1"], p["team2"]),
    )


def md_cell(value):
    # Submitted text is data; do not allow it to inject rendered HTML or table columns.
    return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ")


def write(report: Report, out: Path, cfg: dict):
    out.mkdir(parents=True, exist_ok=True)
    report.findings.sort(
        key=lambda f: (
            f["team"],
            f["track"],
            f["module"],
            f["message"],
            json.dumps(clean(f["evidence"]), sort_keys=True),
        )
    )
    report.pairs.sort(
        key=lambda p: (
            p["kind"],
            p["team1"],
            p["team2"],
            p["track"],
            p.get("file1", ""),
            p.get("file2", ""),
        )
    )
    report.reference_matches.sort(
        key=lambda item: (
            item["team"],
            item["track"],
            item["file"],
            item["method"],
            json.dumps(clean(item), sort_keys=True),
        )
    )
    payload = clean(
        {
            "schema_version": 1,
            "adjudication": "human_review_only",
            "caveat": CAVEAT,
            "metadata": report.metadata,
            "teams": report.teams,
            "findings": report.findings,
            "pairs": report.pairs,
            "reference_matches": report.reference_matches,
            "plagiarism_verdict": None,
            "human_decision": None,
            "originality_established": False,
        }
    )
    (out / "findings.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    fields = [
        "kind",
        "team1",
        "team2",
        "track",
        "base_model",
        "score",
        "severity",
        "mean",
        "median",
        "weighted_cosine",
        "max_layer_cosine",
        "fraction_above_high",
        "shared_layers",
        "identical_file",
        "file1",
        "file2",
        "z_score",
        "percentile",
        "evidence_json",
        "method",
    ]
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        reference_rows = [
            {
                **item,
                "team1": item["team"],
                "team2": "; ".join(origin["id"] for origin in item["references"]),
                "file1": item["file"],
                "file2": "; ".join(origin["path"] for origin in item["references"]),
            }
            for item in report.reference_matches
        ]
        for pair in [*report.pairs, *reference_rows]:
            row = {k: clean(pair.get(k)) for k in fields}
            row.update(
                {
                    "z_score": pair.get("background", {}).get("z_score"),
                    "percentile": pair.get("background", {}).get("percentile"),
                    "evidence_json": json.dumps(clean(pair), sort_keys=True, allow_nan=False),
                }
            )
            # CSV spreadsheet formula injection protection for untrusted names/paths.
            for key, value in row.items():
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
                    row[key] = "'" + value
            writer.writerow(row)
    rows = team_rows(report)
    columns = [
        "team",
        "validation",
        "adapter",
        "code",
        "references",
        "compliance",
        "git",
        "incomplete",
    ]
    md = [
        "# Triadcheck review report",
        "",
        CAVEAT,
        "",
        "| Team | Adapter validation | Max adapter similarity (partner) | Max code similarity (partner) | Reference matches | Compliance flags | Git flags | Incomplete scans |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    md.extend("| " + " | ".join(md_cell(row[key]) for key in columns) + " |" for row in rows)
    md.extend(
        [
            "",
            "## Ranked suspicious pairs",
            "",
            "Scores are review signals; inspect shared-layer coverage and matching snippets.",
            "",
        ]
    )
    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; style-src 'unsafe-inline'; img-src data:\">",
        "<title>Triadcheck review report</title><style>body{font:15px system-ui;margin:2rem;color:#172535;background:#f6f8fa}table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #ccd4dd;padding:.6rem;text-align:left;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:0}details{background:white;margin:.8rem 0;padding:1rem}summary{cursor:pointer}small{color:#526271}.diff{table-layout:fixed}.heat{width:auto}.heat td{min-width:5rem;text-align:center}h1,h2{color:#142c4e}</style><body>",
        f"<h1>Triadcheck review report</h1><p>{html.escape(CAVEAT)}</p><table><tr>"
        + "".join(f"<th>{html.escape(k)}</th>" for k in columns)
        + "</tr>",
    ]
    parts.extend(
        "<tr>" + "".join(f"<td>{html.escape(str(row[key]))}</td>" for key in columns) + "</tr>"
        for row in rows
    )
    parts.append(
        "</table><h2>Pairwise heatmaps</h2><p>Each cell shows the maximum score for that kind of comparison. Missing comparisons are blank, not zero.</p>"
    )
    names = sorted(report.teams)
    for kind in ("adapter", "code", "weights"):
        if not any(p["kind"] == kind for p in report.pairs):
            continue
        parts.append(
            f"<h3>{kind}</h3><table class='heat'><tr><th>Team</th>"
            + "".join(f"<th>{html.escape(n)}</th>" for n in names)
            + "</tr>"
        )
        for name in names:
            cells = [f"<tr><th>{html.escape(name)}</th>"]
            for partner in names:
                scores = [
                    p["score"]
                    for p in report.pairs
                    if p["kind"] == kind
                    and {name, partner} == {p["team1"], p["team2"]}
                    and p["score"] is not None
                ]
                if name == partner or not scores:
                    cells.append("<td>—</td>")
                else:
                    score = max(scores)
                    opacity = min(1.0, max(0.0, score)) * 0.65
                    cells.append(
                        f"<td style='background:rgba(225,70,55,{opacity:.3f})'>{score:.4f}</td>"
                    )
            parts.append("".join(cells) + "</tr>")
        parts.append("</table>")
    parts.append("<h2>Ranked suspicious pairs</h2>")
    for index, pair in enumerate(ranked(report)[: cfg["top_k"]], 1):
        title = f"{index}. {pair['team1']} ↔ {pair['team2']} · {pair['kind']} · {pair['score']:.6f} · {pair['severity']}"
        md.extend(
            [
                f"### {md_cell(title)}",
                "",
                "```json",
                json.dumps(clean(pair), indent=2, sort_keys=True),
                "```",
                "",
            ]
        )
        parts.append(
            f"<details open><summary>{html.escape(title)}</summary><pre>{html.escape(json.dumps(clean(pair), indent=2, sort_keys=True))}</pre>"
        )
        for match in pair.get("matches", []):
            parts.append(
                "<table class='diff'><tr>"
                + "".join(
                    f"<th>{html.escape(match[side]['file'])} · lines {match[side]['lines']}</th>"
                    for side in ("left", "right")
                )
                + "</tr><tr>"
                + "".join(
                    f"<td><pre>{html.escape(match[side]['snippet'])}</pre></td>"
                    for side in ("left", "right")
                )
                + "</tr></table>"
            )
        parts.append("</details>")
    md.extend(
        [
            "## Indexed and local reference evidence",
            "",
            "Sampled/partial evidence is distinct from complete-file or complete-tensor equality. Reference matches never establish a plagiarism verdict.",
            "",
        ]
    )
    parts.append(
        "<h2>Indexed and local reference evidence</h2><p>Sampled/partial evidence is distinct from complete-file or complete-tensor equality. Reference matches never establish a plagiarism verdict.</p>"
    )
    for match in report.reference_matches:
        title = f"[{match['severity']}] {match['team']}/{match['track']} · {match['method']} · {match['file']}"
        md.extend(
            [
                f"### {md_cell(title)}",
                "",
                "```json",
                json.dumps(clean(match), indent=2, sort_keys=True),
                "```",
                "",
            ]
        )
        parts.append(
            f"<details><summary>{html.escape(title)}</summary><pre>{html.escape(json.dumps(clean(match), indent=2, sort_keys=True))}</pre></details>"
        )
    for team in names:
        md.extend([f"## Findings: {md_cell(team)}", ""])
        parts.append(f"<h2>Findings: {html.escape(team)}</h2>")
        for finding in (f for f in report.findings if f["team"] == team):
            title = f"[{finding['severity']}] {finding['track']}/{finding['module']}: {finding['message']}"
            md.extend(
                [
                    f"### {md_cell(title)}",
                    "",
                    f"Proves: {md_cell(finding['proves'])}",
                    "",
                    f"Does not prove: {md_cell(finding['does_not_prove'])}",
                    "",
                    "```json",
                    json.dumps(clean(finding["evidence"]), indent=2, sort_keys=True),
                    "```",
                    "",
                ]
            )
            parts.append(
                f"<details><summary>{html.escape(title)}</summary><p>Proves: {html.escape(finding['proves'])}</p><p>Does not prove: {html.escape(finding['does_not_prove'])}</p><pre>{html.escape(json.dumps(clean(finding['evidence']), indent=2, sort_keys=True))}</pre></details>"
            )
    md.extend(
        [
            "## Scan metadata",
            "",
            "```json",
            json.dumps(clean(report.metadata), indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    parts.append(
        f"<h2>Scan metadata</h2><pre>{html.escape(json.dumps(clean(report.metadata), indent=2, sort_keys=True))}</pre></body></html>"
    )
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8")
