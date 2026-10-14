from __future__ import annotations

import re

from .core import WEIGHT_EXTS, Entry, Report, files, inside, read_json, source_file

RULES = [
    (
        "CHESS-ENGINE",
        "high",
        "Engine integration",
        r"\b(?:stockfish|fairy.stockfish|lc0|leela|komodo|chess\.engine|popen_uci|SimpleEngine|nnue)\b",
    ),
    (
        "CHESS-BOOK",
        "high",
        "Opening book integration",
        r"\bchess\.polyglot\b|\b(?:opening_book|polyglot|book_moves)\b",
    ),
    (
        "CHESS-TABLEBASE",
        "high",
        "Tablebase integration",
        r"\bchess\.syzygy\b|\b(?:gaviota|tablebase|syzygy)\b",
    ),
    (
        "CHESS-EXTRA-MODEL",
        "review",
        "Learned-model library import",
        r"(?:\b(?:import|from)\s+(?:torch|tensorflow|onnxruntime|sklearn|llama_cpp|transformers)\b|\brequire\s*\(\s*['\"](?:torch|tensorflow|onnxruntime|sklearn|llama_cpp|transformers))",
    ),
    (
        "CHESS-EXTRA-MODEL",
        "review",
        "Model-loading call",
        r"\b(?:from_pretrained|torch\.load|load_model|InferenceSession|joblib\.load|pickle\.load|Llama\s*\()",
    ),
    (
        "CHESS-NETWORK",
        "review",
        "Network library reference",
        r"\b(?:requests|urllib|httpx|socket|huggingface_hub|aiohttp)\b",
    ),
    (
        "CHESS-NETWORK",
        "high",
        "Network or download call",
        r"\b(?:(?:requests|httpx)\.(?:get|post|put|request|Client|AsyncClient)|urlopen|urlretrieve|socket\.(?:socket|create_connection)|hf_hub_download|snapshot_download|wget|curl)\b|\bpip(?:3)?\s+install\b",
    ),
    (
        "CHESS-MODEL-MOVE",
        "review",
        "Possible code-selected move fallback",
        r"\b(?:random\.choice|choice)\s*\([^\n]*(?:legal|moves)|\b(?:legal_moves|legal|moves)\s*\[\s*0\s*\]|\bnext\s*\(\s*iter\s*\([^\n]*legal_moves",
    ),
    (
        "CHESS-ENGINE",
        "review",
        "Possible handcrafted engine search",
        r"\b(?:alpha_beta|alphabeta|negamax|minimax|piece_square|piece.square.table|PST)\b",
    ),
]


def run(entries: list[Entry], cfg: dict, report: Report, baselines=()):
    # Exact baseline lines can excuse SDK gateway calls; comments in submissions do not.
    allowed_lines = {" ".join(line.split()) for s in baselines for line in s.text.splitlines()}
    for entry in entries:
        if entry.track != "chess":
            continue
        try:
            allowed_adapter = None
            try:
                manifest_path = entry.manifest or entry.root / "submission.json"
                declared = read_json(manifest_path).get("adapter")
                if isinstance(declared, str) and inside(
                    entry.root, manifest_path.parent / declared
                ):
                    candidate = (manifest_path.parent / declared).resolve()
                    if candidate == (manifest_path.parent / "assets" / "adapter").resolve():
                        allowed_adapter = candidate
            except Exception as exc:
                report.error(entry, "compliance", exc)
            for path in files(entry.root, cfg, artifacts=True):
                relative = path.relative_to(entry.root).as_posix()

                def flag(severity, message, rule, evidence=None, entry=entry, relative=relative):
                    report.add(
                        entry,
                        "compliance",
                        severity,
                        message,
                        {"file": relative, **(evidence or {})},
                        rule=rule,
                        proves="The listed artifact or static pattern is present in the submitted harness.",
                        does_not_prove="Static patterns do not establish execution, intent, or a definitive violation. Allowed SDK gateway use and approved-model loading require contextual review.",
                    )

                ext = path.suffix.lower()
                with path.open("rb") as stream:
                    prefix = stream.read(4096)
                magic = prefix[:4]
                if (
                    magic == b"\x7fELF"
                    or prefix[:2] == b"MZ"
                    or magic
                    in {
                        b"\xfe\xed\xfa\xce",
                        b"\xce\xfa\xed\xfe",
                        b"\xfe\xed\xfa\xcf",
                        b"\xcf\xfa\xed\xfe",
                        b"\xca\xfe\xba\xbe",
                    }
                ):
                    # Java .class has CAFEBABE too: don't call it a Mach-O executable.
                    if ext != ".class":
                        flag(
                            "high",
                            "Bundled executable (inspect for engine use)",
                            "CHESS-ENGINE",
                            {"magic": magic.hex()},
                        )
                if re.search(
                    rb"stockfish|fairy.stockfish|lc0|leela|komodo", prefix, re.I
                ) and not source_file(path):
                    flag(
                        "high",
                        "Engine string in binary artifact",
                        "CHESS-ENGINE",
                        {"line": None, "offset_region": [0, len(prefix)]},
                    )
                if ext == ".nnue":
                    flag("high", "NNUE engine network", "CHESS-ENGINE")
                if ext in {".rtbw", ".rtbz", ".gtb"}:
                    flag("high", "Tablebase artifact", "CHESS-TABLEBASE")
                if ext in {".bin", ".pgn", ".epd"}:
                    flag(
                        "review" if ext == ".pgn" else "high",
                        "Possible opening book or precomputed chess data",
                        "CHESS-BOOK",
                        {
                            "bytes": path.stat().st_size,
                            "polyglot_record_size_compatible": path.stat().st_size > 0
                            and path.stat().st_size % 16 == 0
                            if ext == ".bin"
                            else None,
                        },
                    )
                if ext in WEIGHT_EXTS and not (
                    ext == ".safetensors"
                    and allowed_adapter
                    and path.resolve() == allowed_adapter / "adapter_model.safetensors"
                ):
                    flag(
                        "high",
                        "Model weight artifact outside declared adapter",
                        "CHESS-EXTRA-MODEL",
                        {"bytes": path.stat().st_size},
                    )
                if not source_file(path):
                    continue
                if path.stat().st_size > cfg["code"]["max_file_bytes"]:
                    flag(
                        "review",
                        "Source too large for static scan",
                        "SCAN-INCOMPLETE",
                        {"bytes": path.stat().st_size},
                    )
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                for number, line in enumerate(text.splitlines(), 1):
                    for rule, severity, label, pattern in RULES:
                        match = re.search(
                            pattern,
                            line,
                            re.I
                            if rule in {"CHESS-ENGINE", "CHESS-BOOK", "CHESS-TABLEBASE"}
                            else 0,
                        )
                        if not match:
                            continue
                        if rule == "CHESS-NETWORK":
                            baseline = " ".join(line.split()) in allowed_lines
                            gateway = any(
                                re.search(pattern, line)
                                for pattern in cfg["scan"]["allowed_gateway_patterns"]
                            )
                            if baseline or gateway:
                                flag(
                                    "info",
                                    "Recognized SDK/configured gateway network pattern",
                                    rule,
                                    {
                                        "line": number,
                                        "snippet": line[:500],
                                        "baseline_line": baseline,
                                        "configured_gateway": gateway,
                                    },
                                )
                                continue
                        flag(
                            severity,
                            label,
                            rule,
                            {"line": number, "snippet": line[:500], "matched": match.group()},
                        )
                fen_count = len(
                    re.findall(r"[prnbqkPRNBQK1-8]+(?:/[prnbqkPRNBQK1-8]+){7}\s+[wb]\s+", text)
                )
                move_count = len(re.findall(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b", text))
                if fen_count >= 50 or (
                    move_count >= 1000 and len(text) >= cfg["scan"]["large_data_bytes"]
                ):
                    flag(
                        "review",
                        "Large FEN/move table",
                        "CHESS-BOOK",
                        {"fen_count": fen_count, "move_count": move_count},
                    )
        except Exception as exc:
            report.error(entry, "compliance", exc)
