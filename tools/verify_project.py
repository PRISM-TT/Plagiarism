"""Verify the published source tree without fetching or executing model weights."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chroma_guard.database import Database


def main():
    subprocess.run(
        [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
        cwd=ROOT, check=True,
    )
    path = ROOT / 'chroma_guard/data/references.sqlite3'
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    db = Database(path)
    try:
        assert db.conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert not db.conn.execute('PRAGMA foreign_key_check').fetchall()
        coverage = json.loads((ROOT / 'chroma_guard/data/coverage.json').read_text(encoding='utf8'))
        actual = db.stats()
        for key in ('sources', 'reference_repositories', 'unique_artifacts', 'unique_weight_artifacts'):
            assert actual[key] == coverage[key], (key, actual[key], coverage[key])
        assert db.llm_coverage() == coverage['llm_references']
        docs = [ROOT / 'README.md']
        for game in ('uno', 'bluff', 'chess'):
            inventory = ROOT / f'docs/{game.upper()}_REPOSITORIES.md'
            text = inventory.read_text(encoding='utf8')
            for row in db.conn.execute('SELECT DISTINCT url FROM sources WHERE game IN (?,?)', (game, 'llm')):
                assert not row[0] or row[0] in text, (game, row[0])
            docs.extend([inventory, ROOT / f'docs/{game.upper()}.md'])
        for document in docs:
            for target in re.findall(r'\]\(([^)]+)\)', document.read_text(encoding='utf8')):
                if target.startswith(('https://', 'http://', '#')):
                    continue
                assert (document.parent / target.split('#', 1)[0]).exists(), (document, target)
        assert before == hashlib.sha256(path.read_bytes()).hexdigest()
        print(json.dumps({'status': 'passed', 'database_integrity': 'ok', 'coverage': actual,
                          'repository_lists_and_documentation_links': 'passed',
                          'reference_database_unchanged': True}, indent=2))
    finally:
        db.close()


if __name__ == '__main__':
    main()
