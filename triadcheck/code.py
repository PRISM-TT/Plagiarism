from __future__ import annotations

import ast
import hashlib
import keyword
import re
import tokenize
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from io import StringIO
from itertools import combinations
from pathlib import Path

from .core import Entry, Report, files, source_file


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def normalized_text(text: str) -> str:
    return " ".join(text.split()).strip()


class Normalize(ast.NodeTransformer):
    def visit_Name(self, node):
        node.id = "NAME"
        return node

    def visit_arg(self, node):
        node.arg = "NAME"
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        node.attr = "NAME"
        return self.generic_visit(node)

    def visit_Constant(self, node):
        # Retain literal type, not value.
        node.value = (
            "LITERAL"
            if isinstance(node.value, str)
            else 0
            if isinstance(node.value, (int, float, complex))
            else None
        )
        return node

    def visit_alias(self, node):
        node.name, node.asname = "NAME", "NAME"
        return node

    def visit_keyword(self, node):
        if node.arg is not None:
            node.arg = "NAME"
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        node.name = "NAME"
        node.body = drop_docstring(node.body)
        return self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        node.name = "NAME"
        node.body = drop_docstring(node.body)
        return self.generic_visit(node)

    def visit_Module(self, node):
        node.body = drop_docstring(node.body)
        return self.generic_visit(node)


def drop_docstring(body):
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def ast_tokens(tree):
    tokens = []

    def walk(node, line=1):
        line = getattr(node, "lineno", line)
        tokens.append((type(node).__name__, line))
        for field, value in ast.iter_fields(node):
            if field == "ctx":
                continue
            if isinstance(value, ast.AST):
                walk(value, line)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        walk(item, line)
                    else:
                        tokens.append((field + ":NAME", line))
            elif value is not None:
                tokens.append(
                    (field + ":" + str(value) if field == "value" else field + ":NAME", line)
                )

    walk(tree)
    return tokens


LEXER = re.compile(
    r"(?P<comment>//[^\n]*|/\*[\s\S]*?\*/|\#[^\n]*)|(?P<string>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(?P<word>[A-Za-z_$][\w$]*)|(?P<number>\b\d+(?:\.\d+)?\b)|(?P<symbol>[^\s])"
)
KEYWORDS = set(keyword.kwlist) | set(
    "function let const var return if else for while switch case break continue class public private static void int float double new import from export async await true false null fn mut impl struct package func range select defer include define".split()
)


def lexical(text):
    tokens, strings = [], []
    line, previous = 1, 0
    for match in LEXER.finditer(text):
        line += text[previous : match.start()].count("\n")
        kind, value = match.lastgroup, match.group()
        if kind == "string":
            strings.append((value[1:-1], line, line + value.count("\n")))
        if kind != "comment":
            norm = (
                "STRING"
                if kind == "string"
                else "NUMBER"
                if kind == "number"
                else "NAME"
                if kind == "word" and value not in KEYWORDS
                else value
            )
            tokens.append((norm, line))
        line += value.count("\n")
        previous = match.end()
    return tokens, strings


def fingerprints(tokens, k, window):
    """Rightmost minimum in each window of stable SHA256 token k-grams."""
    grams = [
        (
            digest("\0".join(t for t, _ in tokens[i : i + k])),
            min(line for _, line in tokens[i : i + k]),
            max(line for _, line in tokens[i : i + k]),
        )
        for i in range(max(0, len(tokens) - k + 1))
    ]
    selected = {}
    if not grams:
        return selected
    width = min(window, len(grams))
    for i in range(len(grams) - width + 1):
        index = min(range(i, i + width), key=lambda j: (grams[j][0], -j))
        value, start, end = grams[index]
        selected.setdefault(value, []).append((start, end))
    return {h: sorted(set(spans)) for h, spans in selected.items()}


@dataclass
class Source:
    team: str
    track: str
    path: str
    text: str
    fingerprints: dict
    strings: dict
    readme: dict
    normalized_hash: str
    structure_hash: str


def make_source(team, track, path, text, cfg):
    settings = cfg["code"]
    if Path(path).suffix.lower() == ".py":
        tree = ast.parse(text)
        strings = [
            (n.value, n.lineno, n.end_lineno)
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        ]
        tree = Normalize().visit(tree)
        tokens = ast_tokens(tree)
        structure = digest(
            "\n".join(sorted(ast.dump(node, include_attributes=False) for node in tree.body))
        )
        raw_tokens = tokenize.generate_tokens(StringIO(text).readline)
        normalized = digest(
            "\0".join(
                t.string
                for t in raw_tokens
                if t.type
                not in {
                    tokenize.COMMENT,
                    tokenize.NL,
                    tokenize.NEWLINE,
                    tokenize.INDENT,
                    tokenize.DEDENT,
                    tokenize.ENDMARKER,
                    tokenize.ENCODING,
                }
            )
        )
    else:
        tokens, strings = lexical(text)
        structure = ""
        # Normalized lexer identity is already a variable/literal-independent signal.
        normalized = digest("\0".join(t for t, _ in tokens))
    prompts = {}
    for raw_value, line, endline in strings:
        value = normalized_text(raw_value)
        if len(value) >= settings["min_prompt_chars"]:
            prompts.setdefault(digest(value), []).append((line, endline))
            words, offset, previous = [], 0, 0
            for match in re.finditer(r"\S+", raw_value):
                offset += raw_value[previous : match.start()].count("\n")
                words.append((match.group().lower(), min(endline, line + offset)))
                previous = match.end()
            for h, spans in fingerprints(words, settings["k"], 1).items():
                prompts.setdefault(h, []).extend(spans)
    readme = {}
    if "readme" in Path(path).name.lower() or Path(path).suffix == ".md":
        words = []
        line, previous = 1, 0
        for match in re.finditer(r"\w+", text):
            line += text[previous : match.start()].count("\n")
            words.append((match.group().lower(), line))
            previous = match.end()
        readme = fingerprints(words, settings["k"], settings["window"])
    fp = (
        fingerprints(tokens, settings["k"], settings["window"])
        if len(tokens) >= settings["min_tokens"]
        else {}
    )
    return Source(team, track, path, text, fp, prompts, readme, normalized, structure)


def collect(entries, cfg, report):
    sources = []
    for entry in entries:
        try:
            for path in files(entry.root, cfg):
                if not source_file(path):
                    continue
                if path.name in cfg["code"]["metadata_filenames"]:
                    continue
                relative = path.relative_to(entry.root).as_posix()
                if path.stat().st_size > cfg["code"]["max_file_bytes"]:
                    report.add(
                        entry,
                        "code",
                        "review",
                        "Source exceeds scan size limit",
                        {"file": relative},
                    )
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                if "@generated" in text[:500].lower() or "do not edit" in text[:500].lower():
                    continue
                try:
                    sources.append(make_source(entry.team, entry.track, relative, text, cfg))
                except (SyntaxError, tokenize.TokenError, IndentationError) as exc:
                    report.add(
                        entry,
                        "code",
                        "review",
                        "Python normalization failed; using lexer",
                        {"file": relative, "error": str(exc)},
                    )
                    source = make_source(entry.team, entry.track, relative + ".txt", text, cfg)
                    source.path = relative
                    sources.append(source)
        except Exception as exc:
            report.error(entry, "code", exc)
    return sources


def baseline_sources(paths, cfg):
    result = []
    for path in paths:
        if path.is_dir():
            for file in files(path, cfg):
                if source_file(file) and file.stat().st_size <= cfg["code"]["max_file_bytes"]:
                    text = file.read_text(encoding="utf-8", errors="replace")
                    try:
                        result.append(make_source("BASELINE", "baseline", str(file), text, cfg))
                    except (SyntaxError, tokenize.TokenError):
                        result.append(
                            make_source("BASELINE", "baseline", str(file) + ".txt", text, cfg)
                        )
        elif zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                for info in sorted(archive.infolist(), key=lambda x: x.filename):
                    # Read in place; never extract untrusted paths.
                    if (
                        not info.is_dir()
                        and source_file(Path(info.filename))
                        and info.file_size <= cfg["code"]["max_file_bytes"]
                        and not any(
                            p in {".git", "node_modules", "vendor"}
                            for p in Path(info.filename).parts
                        )
                    ):
                        text = archive.read(info).decode("utf-8", errors="replace")
                        try:
                            result.append(
                                make_source("BASELINE", "baseline", info.filename, text, cfg)
                            )
                        except (SyntaxError, tokenize.TokenError):
                            result.append(
                                make_source(
                                    "BASELINE", "baseline", info.filename + ".txt", text, cfg
                                )
                            )
        else:
            raise ValueError(f"Baseline must be a directory or ZIP: {path}")
    return result


def subtract(sources, baselines, cfg):
    inventory = {}
    for attr in ("fingerprints", "strings", "readme"):
        base = set().union(*(getattr(s, attr).keys() for s in baselines))
        teams = {}
        for source in sources:
            for value in getattr(source, attr):
                teams.setdefault(value, set()).add(source.team)
        common = {h for h, names in teams.items() if len(names) > cfg["code"]["common_teams"]}
        ignored = base | common
        inventory[attr] = {"baseline": len(base), "common": len(common)}
        for source in sources:
            setattr(
                source,
                attr,
                {h: spans for h, spans in getattr(source, attr).items() if h not in ignored},
            )
    return inventory


def overlap(left, right):
    shared = left.keys() & right.keys()
    if not left or not right:
        return 0.0, shared
    return 2 * len(shared) / (len(left) + len(right)), shared


def snippet(source, span):
    start, end = span
    lines = source.text.splitlines()
    end = min(end, start + 12)
    return {
        "file": source.path,
        "lines": [start, end],
        "snippet": "\n".join(
            f"{n}: {lines[n - 1]}" for n in range(start, min(end, len(lines)) + 1)
        ),
    }


def pair_worker(task):
    left, right, cfg = task
    evidence, all_sets = [], {}
    for category in ("fingerprints", "strings", "readme"):
        left_hashes = set().union(*(getattr(s, category).keys() for s in left))
        right_hashes = set().union(*(getattr(s, category).keys() for s in right))
        score = (
            2 * len(left_hashes & right_hashes) / (len(left_hashes) + len(right_hashes))
            if left_hashes and right_hashes
            else 0.0
        )
        all_sets[category] = {
            "score": score,
            "shared": len(left_hashes & right_hashes),
            "count1": len(left_hashes),
            "count2": len(right_hashes),
        }
    best = 0.0
    for a in left:
        for b in right:
            metrics = {}
            for category in ("fingerprints", "strings", "readme"):
                score, shared = overlap(getattr(a, category), getattr(b, category))
                metrics[category] = score
                if shared and len(evidence) < 40:
                    # Strongest matching span is representative, with exact original line numbers.
                    h = sorted(shared)[0]
                    evidence.append(
                        {
                            "category": category,
                            "score": score,
                            "left": snippet(a, getattr(a, category)[h][0]),
                            "right": snippet(b, getattr(b, category)[h][0]),
                        }
                    )
            # Identical/structural indicators never bypass baseline/common subtraction.
            identity = bool(
                a.fingerprints and b.fingerprints and a.normalized_hash == b.normalized_hash
            )
            reordered = bool(
                a.fingerprints
                and b.fingerprints
                and a.structure_hash
                and a.structure_hash == b.structure_hash
            )
            score = max(*metrics.values(), 1.0 if identity or reordered else 0.0)
            best = max(best, score)
            if (identity or reordered) and len(evidence) < 40:
                evidence.append(
                    {
                        "category": "normalized_identity" if identity else "reordered_functions",
                        "score": 1.0,
                        "left": snippet(a, (1, min(13, len(a.text.splitlines())))),
                        "right": snippet(b, (1, min(13, len(b.text.splitlines())))),
                    }
                )
    score = max(best, *(v["score"] for v in all_sets.values()))
    return {
        "kind": "code",
        "team1": left[0].team,
        "team2": right[0].team,
        "track": left[0].track
        if left[0].track == right[0].track
        else left[0].track + "/" + right[0].track,
        "track1": left[0].track,
        "track2": right[0].track,
        "score": score,
        "aggregate": all_sets,
        "best_file_score": best,
        "matches": evidence,
    }


def run(entries: list[Entry], cfg: dict, report: Report, baseline_paths):
    sources = collect(entries, cfg, report)
    baselines = baseline_sources(baseline_paths, cfg)
    report.metadata["code_subtraction"] = subtract(sources, baselines, cfg)
    grouped = {}
    for source in sources:
        grouped.setdefault((source.team, source.track), []).append(source)
    tasks = [
        (left, right, cfg)
        for (t1, track1), (t2, track2) in combinations(sorted(grouped), 2)
        if t1 != t2
        for left, right in [(grouped[t1, track1], grouped[t2, track2])]
    ]
    if cfg["code"]["workers"] > 1 and tasks:
        with ProcessPoolExecutor(max_workers=cfg["code"]["workers"]) as pool:
            pairs = list(pool.map(pair_worker, tasks))
    else:
        pairs = [pair_worker(task) for task in tasks]
    for pair in pairs:
        pair["severity"] = (
            "high"
            if pair["score"] >= cfg["thresholds"]["code_high"]
            else "review"
            if pair["score"] >= cfg["thresholds"]["code_review"]
            else "info"
        )
        report.pairs.append(pair)
        if pair["severity"] != "info":
            for team, other in ((pair["team1"], pair["team2"]), (pair["team2"], pair["team1"])):
                track = pair["track1"] if team == pair["team1"] else pair["track2"]
                report.add(
                    Entry(team, track, Path(".")),
                    "code",
                    pair["severity"],
                    f"Source/prompt similarity with {other}",
                    pair,
                    proves="Normalized code, literal, or README fingerprints overlap after baseline and common-code removal.",
                    does_not_prove="Similarity is not proof of copying. Normalization, short functions, common idioms, and independently written prompts can produce matches.",
                )
