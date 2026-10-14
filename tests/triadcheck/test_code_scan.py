import zipfile

from triadcheck import code, scan
from triadcheck.core import Entry, Report

ONE = """# A comment\ndef pick(values, scores):\n    result = []\n    for value in values:\n        if scores.get(value, 0) > 0:\n            result.append((scores[value], value))\n    return sorted(result, reverse=True)\n"""
TWO = """def rank(items, weights):\n    chosen = []\n    for item in items:\n        if weights.get(item, 0) > 0:\n            chosen.append((weights[item], item))\n    return sorted(chosen, reverse=True)\n"""
UNRELATED = """import json\nclass State:\n    def __init__(self):\n        self.board = {}\n    def dump(self, target):\n        with open(target, "w") as stream:\n            json.dump(self.board, stream)\n"""


def source_entry(tmp_path, team, source):
    root = tmp_path / team / "chess"
    root.mkdir(parents=True, exist_ok=True)
    (root / "agent.py").write_text(source)
    return Entry(team, "chess", root)


def test_renamed_unrelated_baseline(tmp_path, cfg):
    one, two, other = [
        source_entry(tmp_path, name, text)
        for name, text in (("one", ONE), ("two", TWO), ("other", UNRELATED))
    ]
    report = Report()
    code.run([one, two, other], cfg, report, [])
    pair = next(p for p in report.pairs if {p["team1"], p["team2"]} == {"one", "two"})
    assert pair["score"] > 0.70
    assert pair["matches"][0]["left"]["lines"][0] >= 1
    different = next(p for p in report.pairs if {p["team1"], p["team2"]} == {"one", "other"})
    assert different["score"] < 0.40
    baseline = tmp_path / "sdk.zip"
    with zipfile.ZipFile(baseline, "w") as z:
        z.writestr("sdk/agent.py", ONE)
    report = Report()
    code.run([one, two], cfg, report, [baseline])
    assert report.pairs[0]["score"] == 0


def test_reordered_and_common(tmp_path, cfg):
    function = "\ndef encode(values):\n    return {str(index): value for index, value in enumerate(values)}\n"
    one = source_entry(tmp_path, "one", ONE + function)
    two = source_entry(tmp_path, "two", function + TWO)
    report = Report()
    code.run([one, two], cfg, report, [])
    assert report.pairs[0]["score"] == 1
    assert any(m["category"] == "reordered_functions" for m in report.pairs[0]["matches"])
    entries = [source_entry(tmp_path, f"common{i}", ONE) for i in range(4)]
    report = Report()
    code.run(entries, cfg, report, [])
    assert all(p["score"] == 0 for p in report.pairs)


def test_prompts_and_readme(tmp_path, cfg):
    prompt = "Carefully inspect king safety and tactical threats before returning a legal move."
    one = source_entry(tmp_path, "one", f'PROMPT = "{prompt}"\n' + ONE)
    two = source_entry(tmp_path, "two", f'INSTRUCTIONS = "  {prompt}  "\n' + UNRELATED)
    for entry in (one, two):
        (entry.root / "README.md").write_text(
            "We evaluate forcing checks captures threats then compare king exposure and choose a plan."
        )
    report = Report()
    code.run([one, two], cfg, report, [])
    assert report.pairs[0]["aggregate"]["strings"]["score"] == 1
    assert report.pairs[0]["aggregate"]["readme"]["score"] == 1


def test_static_compliance(tmp_path, cfg):
    entry = source_entry(
        tmp_path,
        "bad",
        """import chess.engine\nimport requests\nENGINE="stockfish"\ndef download():\n    return requests.get("https://example.invalid")\n""",
    )
    (entry.root / "opening.bin").write_bytes(bytes(32))
    (entry.root / "engine.exe").write_bytes(b"MZ\0\0stockfish")
    (entry.root / "board.rtbw").write_bytes(b"fake")
    report = Report()
    scan.run([entry], cfg, report)
    text = str(report.findings)
    for needle in (
        "Engine integration",
        "opening book",
        "Network or download call",
        "Bundled executable",
        "Tablebase artifact",
    ):
        assert needle in text
    assert all(
        f["rule"]
        for f in report.findings
        if f["module"] == "compliance" and f["message"] != "Analysis incomplete"
    )


def test_gateway_baseline_is_info(tmp_path, cfg):
    entry = source_entry(
        tmp_path, "sdk", 'import httpx\nhttpx.post("https://organizer.invalid/move")\n'
    )
    baseline = code.make_source(
        "baseline", "baseline", "sdk.py", (entry.root / "agent.py").read_text(), cfg
    )
    report = Report()
    scan.run([entry], cfg, report, [baseline])
    assert all(
        f["severity"] == "info"
        for f in report.findings
        if f["module"] == "compliance" and f["message"] != "Analysis incomplete"
    )
