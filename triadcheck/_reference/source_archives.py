"""Read organizer-packaged source TARs without extraction or code execution."""

import hashlib
import tarfile
from pathlib import Path, PurePosixPath

from .contracts import contract_bytes
from .docker_context import _recipe
from .fingerprints import MAX_FILE, Budget, scan_bytes
from .images import MAX_IMAGE, MAX_IMAGE_ENTRIES, MAX_IMAGE_EXPANDED, _path


def scan_source_tar(path, game, weights_only=False):
    """Return None for saved images/flat exports; recognize root/wrapped SDK source."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("source/image TAR must be a regular file")
    if path.stat().st_size > MAX_IMAGE:
        raise ValueError("TAR exceeds 8 GiB archive limit")
    with tarfile.open(path, "r:*") as archive:
        entries = {}
        expanded = 0
        for item in archive:
            name = _path(item.name)
            if name in entries:
                raise ValueError("duplicate source/image TAR member")
            entries[name] = item
            expanded += item.size
            if len(entries) > MAX_IMAGE_ENTRIES or expanded > MAX_IMAGE_EXPANDED:
                raise ValueError("source/image TAR metadata resource limit exceeded")
        if "oci-layout" in entries or "manifest.json" in entries:
            return None
        candidates = [
            name
            for name, item in entries.items()
            if item.isfile()
            and PurePosixPath(name).name == "submission.json"
            and len(PurePosixPath(name).parts) <= 2
        ]
        if not candidates:
            return None
        roots = []
        for name in candidates:
            prefix = name.rpartition("/")[0]
            if not prefix or all(n == prefix or n.startswith(prefix + "/") for n in entries if n):
                roots.append(name)
        if not roots:
            return None
        if len(roots) != 1:
            raise ValueError("ambiguous source TAR submission root")
        manifest = roots[0]
        item = entries[manifest]
        if item.size > 65536:
            raise ValueError("submission manifest exceeds 64 KiB")
        contract = contract_bytes(archive.extractfile(item).read(), manifest, game)
        # Unknown manifests are not enough to reinterpret a filesystem export.
        if contract["game"] not in {"triad-uno-v1", "triad-bluff-v1", "triad-chess-v1", "chess"}:
            return None
        prefix = manifest.rpartition("/")[0]
        budget = Budget()
        fps = []
        recipes = []
        ignored = 0
        if weights_only:
            from .weights import declared_paths, is_model_path, model_fingerprints

            declared = declared_paths(contract)
            selected = []
        for name, item in entries.items():
            relative = name[len(prefix) + 1 :] if prefix else name
            if ".git" in PurePosixPath(relative).parts and not (
                weights_only and is_model_path(relative, declared)
            ):
                ignored += 1
                continue
            if item.isdir():
                continue
            if weights_only and not is_model_path(relative, declared):
                continue
            if not item.isfile():
                raise ValueError("source TAR links/special files rejected")
            if item.size < 0 or item.size > MAX_FILE:
                raise ValueError("source TAR file exceeds 512 MiB limit")
            data = archive.extractfile(item).read(MAX_FILE + 1)
            if len(data) != item.size:
                raise ValueError("truncated source TAR payload")
            if weights_only:
                selected.append(relative)
                fps.extend(model_fingerprints(data, path.name + "!" + name, budget))
            else:
                fps.extend(scan_bytes(data, path.name + "!" + name, budget))
            if (
                not weights_only
                and "/" not in relative
                and relative.lower().startswith("dockerfile")
            ):
                recipes.append(_recipe(data, name))
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
    info = {
        "inspection": "packaged_source_archive",
        "format": "source_tar",
        "root": prefix or ".",
        "archive_sha256": sha.hexdigest(),
        "git_metadata_entries_ignored": ignored,
        "scope": "Captured source/weights only; final image, required-file admission and gameplay not validated",
    }
    if weights_only:
        info["weight_scope"] = {
            "mode": "weights_only",
            "selected_model_files": selected,
            "warnings": [
                "Declared model file missing: " + p for p in declared if p not in selected
            ],
        }
    docker = (
        {
            "inspection": "static_source_archive",
            "scan_target": str(path.resolve()),
            "recipes": recipes,
            "final_image_contents_verified": False,
            "build_executed": False,
            "dockerignore_applied": False,
            "scope": "Packaged source files; no build instructions executed",
        }
        if recipes
        else None
    )
    return fps, contract, docker, info
