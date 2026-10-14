"""Bounded local capture intake. No Docker invocation or submission execution."""

from __future__ import annotations

import contextlib
import io
import stat
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from chroma_guard.images import scan_image
from .core import Entry, Report, discover, files, inside, sha256
from .formats import kind

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz")
RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def safe_name(name: str) -> str:
    if not isinstance(name, str) or "\\" in name or name.startswith("/") or "\0" in name:
        raise ValueError("Unsafe captured path")
    parts = PurePosixPath(name).parts
    if not parts or any(
        p in {"..", "."} or ":" in p or p.rstrip(" .") != p or p.split(".")[0].upper() in RESERVED
        for p in parts
    ):
        raise ValueError(f"Unsafe captured path: {name}")
    return "/".join(parts)


class CaptureWriter:
    def __init__(self, destination: Path, cfg: dict):
        self.destination = destination
        self.limits = cfg["intake"]
        self.total = 0
        self.names = set()

    def write(self, name: str, stream, size: int):
        name = safe_name(name)
        if name.casefold() in self.names:
            raise ValueError("Duplicate/case-colliding captured path")
        self.names.add(name.casefold())
        if (
            len(self.names) > self.limits["max_members"]
            or size < 0
            or size > self.limits["max_file_bytes"]
            or self.total + size > self.limits["max_total_bytes"]
        ):
            raise ValueError("Capture expansion/file limit exceeded")
        target = self.destination / name
        if not inside(self.destination, target):
            raise ValueError("Capture path escapes temporary root")
        target.parent.mkdir(parents=True, exist_ok=True)
        read = 0
        with target.open("xb") as output:
            while chunk := stream.read(min(1024 * 1024, size - read + 1)):
                read += len(chunk)
                if read > size:
                    raise ValueError("Captured content exceeds declared size")
                output.write(chunk)
        if read != size:
            raise ValueError("Truncated captured content")
        self.total += read


def capture(path: Path, destination: Path, cfg: dict, image_roots=None):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Capture must be a local regular file")
    if path.stat().st_size > cfg["intake"]["max_archive_bytes"]:
        raise ValueError("Input exceeds capture size limit")
    destination.mkdir(parents=True, exist_ok=True)
    writer = CaptureWriter(destination, cfg)
    metadata = {"input": str(path.resolve()), "sha256": sha256(path), "code_executed": False}
    if path.name.lower().endswith(".zip") and zipfile.is_zipfile(path):
        if image_roots is not None:
            raise ValueError("--image-root requires a saved image")
        metadata["kind"] = "source_zip"
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len(members) > cfg["intake"]["max_members"]:
                raise ValueError("ZIP metadata limit exceeded")
            seen = set()
            for item in members:
                name = safe_name(item.orig_filename.rstrip("/"))
                if name.casefold() in seen:
                    raise ValueError("Duplicate ZIP member")
                seen.add(name.casefold())
                if stat.S_IFMT(item.external_attr >> 16) == stat.S_IFLNK or item.flag_bits & 1:
                    raise ValueError("ZIP links/encryption rejected")
                if item.is_dir() or ".git" in PurePosixPath(name).parts:
                    continue
                with archive.open(item) as stream:
                    writer.write(name, stream, item.file_size)
    elif path.name.lower().endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(path, "r:*") as archive:
            members = []
            for item in archive:
                if len(members) >= cfg["intake"]["max_members"]:
                    raise ValueError("TAR metadata limit exceeded")
                members.append(item)
            names = {item.name.lstrip("./") for item in members}
            saved_image = bool(names & {"manifest.json", "oci-layout", "index.json"})
            if not saved_image:
                if image_roots is not None:
                    raise ValueError("--image-root requires a saved image")
                metadata["kind"] = "source_tar"
                seen = set()
                for item in members:
                    if item.name in {".", "./"} and item.isdir():
                        continue
                    name = safe_name(item.name)
                    if name.casefold() in seen:
                        raise ValueError("Duplicate TAR member")
                    seen.add(name.casefold())
                    if ".git" in PurePosixPath(name).parts:
                        continue
                    if item.isdir():
                        continue
                    if not item.isfile():
                        raise ValueError("Source TAR links/special files rejected")
                    with archive.extractfile(item) as stream:
                        writer.write(name, stream, item.size)
        if saved_image:
            metadata["kind"] = "saved_image"

            def consume(name, data):
                writer.write(name, io.BytesIO(data), len(data))

            _, image = scan_image(path, image_roots, consumer=consume)
            metadata["image"] = image
    else:
        if image_roots is not None:
            raise ValueError("--image-root requires a saved image")
        metadata["kind"] = "single_file"
        with path.open("rb") as stream:
            writer.write(path.name, stream, path.stat().st_size)
    metadata["captured_files"] = len(writer.names)
    metadata["captured_bytes"] = writer.total
    children = list(destination.iterdir())
    root = children[0] if len(children) == 1 and children[0].is_dir() else destination
    manifests = [file for file in files(root, cfg) if file.name == "submission.json"]
    preferred = root / "submission.json"
    if preferred in manifests:
        manifest = preferred
    elif len(manifests) <= 1:
        manifest = manifests[0] if manifests else None
    else:
        raise ValueError("Multiple captured submission manifests; specify a narrower image root")
    return root, manifest, metadata


@contextlib.contextmanager
def entries(root: Path, report: Report, cfg: dict, work_parent: Path):
    """Team/<track> folders and team/<track>.zip/.tar captures share one pipeline."""
    work_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="triadcheck-", dir=work_parent) as work:
        result = discover(root, report)
        for team in sorted(root.iterdir()):
            if not team.is_dir() or team.is_symlink() or team.name.startswith("."):
                continue
            for file in sorted(team.iterdir()):
                for track in ("uno", "bluff", "chess"):
                    if not any(file.name.lower() == track + suffix for suffix in ARCHIVE_SUFFIXES):
                        continue
                    report.teams.setdefault(team.name, {"tracks": [], "validation": "not scanned"})
                    if track in report.teams[team.name]["tracks"]:
                        raise ValueError(f"Ambiguous folder/archive for {team.name}/{track}")
                    report.teams[team.name]["tracks"].append(track)
                    placeholder = Entry(team.name, track, team)
                    try:
                        target, manifest, info = capture(file, Path(work) / team.name / track, cfg)
                        result.append(
                            Entry(team.name, track, target, manifest, str(file.resolve()), info)
                        )
                    except Exception as exc:
                        report.error(placeholder, "intake", exc)
        yield sorted(result, key=lambda entry: (entry.team, entry.track))


@contextlib.contextmanager
def single(path: Path, team: str, track: str, cfg: dict, work_parent: Path, image_roots=None):
    if path.is_symlink():
        raise ValueError("Linked input rejected")
    if path.is_dir():
        if image_roots is not None:
            raise ValueError("--image-root requires a saved image")
        yield Entry(team, track, path.resolve())
    elif (
        not path.name.lower().endswith(ARCHIVE_SUFFIXES)
        or path.is_file()
        and kind(path) in {".npz", ".pt", ".safetensors", ".gguf"}
    ):
        if image_roots is not None or not path.is_file():
            raise ValueError("Single file must exist; --image-root requires a saved image")
        if path.stat().st_size > cfg["intake"]["max_archive_bytes"]:
            raise ValueError("Direct file exceeds inspection limit")
        info = {
            "kind": "single_file",
            "input": str(path.resolve()),
            "sha256": sha256(path),
            "captured_files": 1,
            "captured_bytes": path.stat().st_size,
            "code_executed": False,
        }
        yield Entry(
            team, track, path.resolve().parent, None, str(path.resolve()), info, path.resolve()
        )
    else:
        work_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="triadcheck-", dir=work_parent) as work:
            root, manifest, info = capture(path, Path(work), cfg, image_roots)
            yield Entry(team, track, root, manifest, str(path.resolve()), info)
