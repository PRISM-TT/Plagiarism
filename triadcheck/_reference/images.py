"""Inspect saved Docker layers in memory, resolving a merged view; never extract or run."""

import hashlib
import json
import posixpath
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from .fingerprints import MAX_FILE, Budget, scan_bytes

MAX_IMAGE = 8 * 1024 * 1024 * 1024
MAX_IMAGE_ENTRIES = 100000
MAX_IMAGE_EXPANDED = 16 * 1024 * 1024 * 1024


def image_path(path):
    name = Path(path).name.lower()
    return name.endswith((".tar", ".tar.gz", ".tgz"))


def _path(name):
    if not isinstance(name, str):
        raise ValueError("image member path must be a string")
    if (
        name.startswith(("/", "\\"))
        or "\\" in name
        or ".." in PurePosixPath(name).parts
        or ":" in name.split("/")[0]
    ):
        raise ValueError("unsafe image archive path")
    normalized = posixpath.normpath(name)
    return "" if normalized == "." else normalized


def _inside(path, roots):
    return any(root == "" or path == root or path.startswith(root + "/") for root in roots)


def scan_image(path, roots=None, weights_only=False, consumer=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("saved image must be a regular file")
    if path.stat().st_size > MAX_IMAGE:
        raise ValueError("saved image exceeds 8 GiB archive limit")
    image_sha = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(1024 * 1024):
            image_sha.update(data)
    count = 0
    expanded = 0
    warnings = []
    final = {}
    layers = []
    config = {}
    manifest = None
    image_format = "filesystem_export"
    with tarfile.open(path, "r:*") as outer:
        entries = {}
        for entry in outer:
            count += 1
            if count > MAX_IMAGE_ENTRIES:
                raise ValueError("image archive entry limit exceeded")
            name = _path(entry.name)
            if name in entries:
                raise ValueError("duplicate image archive member")
            if entry.size < 0 or entry.size > MAX_IMAGE:
                raise ValueError("image member size limit exceeded")
            entries[name] = entry

        def json_member(name, cap):
            name = _path(name)
            entry = entries.get(name)
            if not entry or not entry.isfile() or entry.size > cap:
                raise ValueError("missing/invalid image metadata: " + name)
            try:
                return json.load(outer.extractfile(entry))
            except (ValueError, UnicodeError) as e:
                raise ValueError("invalid image metadata: " + str(e)) from e

        if "manifest.json" in entries:
            image_format = "docker_save"
            manifests = json_member("manifest.json", 1024 * 1024)
            if not isinstance(manifests, list) or len(manifests) != 1:
                raise ValueError("export exactly one image; multi-image saves are ambiguous")
            manifest = manifests[0]
            if not isinstance(manifest, dict) or not isinstance(manifest.get("Layers"), list):
                raise ValueError("invalid Docker save manifest")
            if not 1 <= len(manifest["Layers"]) <= 256:
                raise ValueError("invalid/excessive image layers")
            config = json_member(manifest.get("Config"), 1024 * 1024)
            if not isinstance(config, dict):
                raise ValueError("image config must be an object")
            for name in manifest["Layers"]:
                name = _path(name)
                entry = entries.get(name)
                if not entry or not entry.isfile():
                    raise ValueError("missing image layer: " + name)
                layers.append(name)
        elif "oci-layout" in entries or "index.json" in entries:
            image_format = "oci_archive"
            index = json_member("index.json", 1024 * 1024)
            validated_blobs = set()

            def descriptor_member(desc, json_blob=False):
                if not isinstance(desc, dict):
                    raise ValueError("invalid OCI descriptor")
                digest = desc.get("digest", "")
                if (
                    not isinstance(digest, str)
                    or not digest.startswith("sha256:")
                    or len(digest) != 71
                    or any(c not in "0123456789abcdef" for c in digest[7:])
                ):
                    raise ValueError("OCI descriptor must use SHA-256")
                name = "blobs/sha256/" + digest[7:]
                entry = entries.get(name)
                if not entry or not entry.isfile() or desc.get("size") != entry.size:
                    raise ValueError("missing/incorrect OCI blob size")
                if json_blob and entry.size > 1024 * 1024:
                    raise ValueError("OCI metadata size limit exceeded")
                # Validate content addressing before using the declared graph.
                if name not in validated_blobs:
                    stream = outer.extractfile(entry)
                    h = hashlib.sha256()
                    while chunk := stream.read(1024 * 1024):
                        h.update(chunk)
                    if h.hexdigest() != digest[7:]:
                        raise ValueError("OCI blob SHA-256 mismatch")
                    validated_blobs.add(name)
                return json_member(name, 1024 * 1024) if json_blob else name

            for _depth in range(4):
                if not isinstance(index, dict) or index.get("schemaVersion") != 2:
                    raise ValueError("invalid OCI image index")
                descriptors = index.get("manifests")
                if not isinstance(descriptors, list) or len(descriptors) != 1:
                    raise ValueError("export exactly one OCI image/platform")
                manifest = descriptor_member(descriptors[0], True)
                if isinstance(manifest, dict) and "manifests" in manifest:
                    index = manifest
                    continue
                break
            else:
                raise ValueError("OCI index nesting limit exceeded")
            if (
                not isinstance(manifest, dict)
                or manifest.get("schemaVersion") != 2
                or not isinstance(manifest.get("layers"), list)
            ):
                raise ValueError("invalid OCI image manifest")
            if not 1 <= len(manifest["layers"]) <= 256:
                raise ValueError("invalid/excessive OCI layers")
            config = descriptor_member(manifest.get("config"), True)
            if not isinstance(config, dict):
                raise ValueError("image config must be an object")
            for desc in manifest["layers"]:
                media = desc.get("mediaType", "") if isinstance(desc, dict) else ""
                if not media.endswith(
                    (".tar", ".tar+gzip", "rootfs.diff.tar", "rootfs.diff.tar.gzip")
                ):
                    raise ValueError(
                        "unsupported OCI layer compression/media type (plain TAR or gzip required)"
                    )
                layers.append(descriptor_member(desc))
        else:
            layers = [None]  # docker export / plain final filesystem TAR
            warnings.append("Filesystem export has no image config or immutable registry identity")
        runtime = config.get("config") or {}
        if not isinstance(runtime, dict):
            raise ValueError("invalid image runtime config")
        workdir = runtime.get("WorkingDir", "")
        default_roots = roots is None
        if default_roots:
            # A launcher can live in an SDK subdirectory and import a sibling project.
            # Keep conventional application/weight roots even when WORKDIR is set.
            roots = ([workdir] if isinstance(workdir, str) and workdir.strip("/") else []) + [
                "/app",
                "/models",
                "/weights",
            ]
        if not roots:
            raise ValueError("at least one image root is required")
        selected = []
        for root in roots:
            if (
                not isinstance(root, str)
                or not root.startswith("/")
                or "\\" in root
                or ".." in PurePosixPath(root).parts
            ):
                raise ValueError("--image-root must be an absolute container path without ..")
            selected.append(posixpath.normpath(root).strip("/"))

        def open_layer(index):
            if layers[index] is None:
                return tarfile.open(path, "r:*")
            return tarfile.open(fileobj=outer.extractfile(entries[layers[index]]), mode="r:*")

        for index in range(len(layers)):
            upper = {}
            removals = []
            opaque = []
            with open_layer(index) as layer:
                seen = set()
                for item in layer:
                    if item.size < 0 or item.size > MAX_IMAGE:
                        raise ValueError("invalid image layer member size")
                    count += 1
                    expanded += item.size
                    if count > MAX_IMAGE_ENTRIES or expanded > MAX_IMAGE_EXPANDED:
                        raise ValueError("expanded image resource limit exceeded")
                    name = _path(item.name)
                    if name in seen:
                        raise ValueError("duplicate layer member")
                    seen.add(name)
                    base = posixpath.basename(name)
                    parent = posixpath.dirname(name)
                    if manifest and base.startswith(".wh."):
                        if base == ".wh..wh..opq":
                            opaque.append(parent)
                        else:
                            removals.append(posixpath.join(parent, base[4:]))
                        continue
                    if item.isfile():
                        upper[name] = ("file", index, item.name, item.size)
                    elif item.issym():
                        upper[name] = ("symlink", item.linkname)
                    elif item.islnk():
                        upper[name] = ("hardlink", item.linkname)
                    elif item.isdir():
                        upper[name] = ("directory",)
                    elif _inside(name, selected):
                        warnings.append("Special file ignored in selected root: /" + name)
            # Whiteouts hide only lower layers, regardless of member ordering in this layer.
            for name in list(final):
                if any(
                    name == target or name.startswith(target + "/") for target in removals
                ) or any(parent == "" or name.startswith(parent + "/") for parent in opaque):
                    del final[name]
            for name, entry in upper.items():
                if entry[0] != "directory":
                    for child in [p for p in final if p.startswith(name + "/")]:
                        del final[child]
                parent = posixpath.dirname(name)
                while parent:
                    final.setdefault(parent, ("directory",))
                    parent = posixpath.dirname(parent)
                final[name] = entry

        def resolve(name, seen=None):
            seen = set() if seen is None else seen
            if name in seen or len(seen) >= 32:
                raise ValueError("image link cycle/limit")
            seen.add(name)
            parts = name.split("/")
            # Resolve directory symlinks as well as file links, entirely inside the image.
            for i in range(1, len(parts) + 1):
                prefix = "/".join(parts[:i])
                entry = final.get(prefix)
                if entry and entry[0] in ("symlink", "hardlink"):
                    link = entry[1]
                    target = (
                        link.lstrip("/")
                        if link.startswith("/") or entry[0] == "hardlink"
                        else posixpath.join(posixpath.dirname(prefix), link)
                    )
                    target = posixpath.normpath(posixpath.join(target, *parts[i:]))
                    if target == ".." or target.startswith("../") or "\\" in target:
                        raise ValueError("image link escapes container root")
                    return resolve(target, seen)
            return name

        effective_roots = []
        for root in selected:
            try:
                effective_roots.append(resolve(root))
            except ValueError as e:
                warnings.append("/" + root + ": " + str(e))
        if default_roots:
            existing = [r for r in effective_roots if r == "" or r in final]
            effective_roots = existing or effective_roots
            unique = []
            for root in sorted(set(effective_roots), key=lambda r: (len(r), r)):
                if not _inside(root, unique):
                    unique.append(root)
            effective_roots = unique
        requests = defaultdict(list)
        manifests = []
        outside_models = []
        for name, entry in sorted(final.items()):
            inside = _inside(name, effective_roots)
            if weights_only:
                from .weights import is_model_path, model_fingerprints, recognizable_model_file

                if not inside:
                    # Default scope discovers known weight formats throughout the
                    # merged image. Explicit organizer roots remain restrictive.
                    if not default_roots or not recognizable_model_file(name):
                        continue
                    outside_models.append("/" + name)
                # Read SDK scope metadata separately; never compare it as trained weights.
                if posixpath.basename(name) != "submission.json" and not is_model_path(
                    name, image=True
                ):
                    continue
            elif not inside:
                from .weights import recognizable_model_file

                if consumer is None or not default_roots or not recognizable_model_file(name):
                    continue
                outside_models.append("/" + name)
            try:
                target = resolve(name)
                value = final.get(target)
                if value and value[0] == "file":
                    requests[value[1]].append((name, target, value))
                elif entry[0] in ("symlink", "hardlink"):
                    warnings.append("Unresolved image link: /" + name)
            except ValueError as e:
                warnings.append("/" + name + ": " + str(e))
        budget = Budget()
        fps = []
        inspected = set()
        for index, items in sorted(requests.items()):
            needed = defaultdict(list)
            for alias, _target, value in items:
                if (
                    weights_only
                    and posixpath.basename(alias) == "submission.json"
                    and value[3] > 65536
                ):
                    raise ValueError("image submission manifest exceeds 64 KiB")
                if value[3] > MAX_FILE:
                    raise ValueError("selected image file exceeds 512 MiB limit")
                needed[value[2]].append((alias, target))
            with open_layer(index) as layer:
                for item in layer:
                    if item.name not in needed:
                        continue
                    data = layer.extractfile(item).read(MAX_FILE + 1)
                    if len(data) != item.size:
                        raise ValueError("truncated image payload")
                    for alias, _target in needed[item.name]:
                        if consumer is not None:
                            consumer(alias, data)
                        elif (
                            weights_only
                            and posixpath.basename(alias) == "submission.json"
                            and not is_model_path(alias, image=True)
                        ):
                            try:
                                json.loads(data.decode("utf-8-sig"))
                            except (ValueError, UnicodeError):
                                fps.extend(
                                    model_fingerprints(data, path.name + "!merged/" + alias, budget)
                                )
                        elif weights_only:
                            from .weights import model_fingerprints

                            fps.extend(
                                model_fingerprints(data, path.name + "!merged/" + alias, budget)
                            )
                        else:
                            fps.extend(scan_bytes(data, path.name + "!merged/" + alias, budget))
                        inspected.add(alias)
                        if posixpath.basename(alias) == "submission.json" and len(data) <= 65536:
                            try:
                                obj = json.loads(data.decode("utf-8-sig"))
                                summary = (
                                    {
                                        k: obj[k]
                                        for k in (
                                            "game",
                                            "protocol",
                                            "protocol_version",
                                            "model_id",
                                        )
                                        if k in obj
                                    }
                                    if isinstance(obj, dict)
                                    else None
                                )
                                manifests.append({"path": "/" + alias, "data": summary})
                            except (ValueError, UnicodeError):
                                warnings.append("Invalid image submission.json: /" + alias)
        uninspected = sum(e[0] == "file" and name not in inspected for name, e in final.items())
    info = {
        "inspection": "saved_image_final_filesystem",
        "archive_sha256": image_sha.hexdigest(),
        "format": image_format,
        "layer_count": len(layers),
        "selected_roots": ["/" + p for p in effective_roots],
        "uninspected_regular_files": uninspected,
        "working_directory": workdir,
        "final_image_contents_verified": uninspected == 0,
        "scope_selection": "default_application_roots_and_workdir"
        if default_roots
        else "explicit_roots",
        "selected_roots_merged": True,
        "build_executed": False,
        "container_executed": False,
        "warnings": sorted(set(warnings)),
        "submission_manifests": manifests,
        "out_of_root_model_files_inspected": outside_models,
        "scope": "Final visible files in selected container roots only; pass --image-root / to inspect all files within resource limits",
    }
    if not fps and consumer is None:
        warnings.append("No readable payloads found in selected image roots")
    info["warnings"] = sorted(set(warnings))
    return fps, info
