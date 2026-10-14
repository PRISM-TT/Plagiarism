"""Static Docker build-recipe inspection. No Docker command or build step is executed."""

import hashlib
import re
import zipfile
from pathlib import Path, PurePosixPath


def _recipe(data, name):
    if len(data) > 2 * 1024 * 1024:
        raise ValueError("Dockerfile exceeds 2 MiB limit")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeError:
        raise ValueError("Dockerfile is not UTF-8 text") from None
    findings = []
    stages = []
    instructions = []
    pending = ""
    start = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        if not pending and (not line.strip() or line.lstrip().startswith("#")):
            continue
        if not pending:
            start = lineno
        pending += line.strip()
        if pending.endswith("\\"):
            pending = pending[:-1] + " "
            continue
        match = re.match(r"([A-Za-z]+)\s+(.*)", pending)
        if match:
            opcode, value = match.group(1).upper(), match.group(2)
            instructions.append({"line": start, "instruction": opcode})
            if opcode == "FROM":
                parts = value.split()
                images = [p for p in parts if not p.startswith("--")]
                image = images[0] if images else ""
                stages.append(
                    {
                        "line": start,
                        "image": image,
                        "digest_pinned": "@sha256:" in image or image == "scratch",
                    }
                )
            if opcode == "RUN":
                findings.append(
                    {
                        "line": start,
                        "reason": "Build command may install, fetch or generate files; it was not executed",
                    }
                )
            if opcode == "ADD" and re.search(r"(?:https?://|git@)", value):
                findings.append(
                    {
                        "line": start,
                        "reason": "ADD uses an external source absent from the local build context",
                    }
                )
            if opcode in ("COPY", "ADD") and "--from=" in value:
                findings.append(
                    {
                        "line": start,
                        "reason": "Files copied from another build stage/image are not resolved by static inspection",
                    }
                )
        pending = ""
    if pending:
        findings.append(
            {
                "line": start,
                "reason": "Unfinished continuation; build recipe requires organizer validation",
            }
        )
    return {
        "path": name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "stages": stages,
        "instructions": instructions,
        "findings": findings,
    }


def docker_info(path, context=None):
    path = Path(path)
    recipes = []
    scan_target = Path(context) if context is not None else path
    if context is not None:
        if not scan_target.is_dir() or scan_target.is_symlink():
            raise ValueError("--context must be a real directory")
        if not path.is_file() or not path.name.lower().startswith("dockerfile"):
            raise ValueError("--context requires a Dockerfile input")
        if path.is_symlink():
            raise ValueError("Dockerfile symlink rejected")
        recipes.append(_recipe(path.read_bytes(), str(path.resolve())))
    elif path.is_file() and path.name.lower().startswith("dockerfile"):
        if path.is_symlink():
            raise ValueError("Dockerfile symlink rejected")
        recipes.append(_recipe(path.read_bytes(), path.name))
    elif path.is_dir():
        for file in sorted(path.glob("Dockerfile*")):
            if file.is_file() and not file.is_symlink():
                recipes.append(_recipe(file.read_bytes(), file.name))
    elif path.is_file() and path.stat().st_size <= 512 * 1024 * 1024 and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                parts = PurePosixPath(info.filename).parts
                if (
                    not info.is_dir()
                    and len(parts) <= 2
                    and parts[-1].lower().startswith("dockerfile")
                ):
                    if info.file_size > 2 * 1024 * 1024:
                        raise ValueError("Dockerfile exceeds 2 MiB limit")
                    recipes.append(_recipe(z.read(info), info.filename))
    if not recipes:
        return scan_target, None
    return scan_target, {
        "inspection": "static_build_context"
        if scan_target.is_dir() or zipfile.is_zipfile(scan_target)
        else "recipe_only",
        "scan_target": str(scan_target.resolve()),
        "recipes": recipes,
        "final_image_contents_verified": False,
        "build_executed": False,
        "dockerignore_applied": False,
        "scope": "Local files only, including files omitted by .dockerignore; final built image requires separate inspection",
    }
