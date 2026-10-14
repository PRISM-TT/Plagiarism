from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from pathlib import Path

from .contracts import contract_info, starter_hashes
from .docker_context import docker_info
from .fingerprints import scan
from .images import image_path, scan_image
from .source_archives import scan_source_tar

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY,game TEXT NOT NULL CHECK(game IN ('uno','bluff','chess','llm')),
 label TEXT NOT NULL,url TEXT NOT NULL,license TEXT NOT NULL,category TEXT NOT NULL,details TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS artifacts(id INTEGER PRIMARY KEY,sha256 TEXT UNIQUE NOT NULL,size INTEGER NOT NULL,
 kind TEXT NOT NULL,canonical TEXT,shape TEXT,features TEXT NOT NULL,sketches TEXT NOT NULL,tensor_bytes INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS origins(artifact_id INTEGER REFERENCES artifacts(id),source_id TEXT REFERENCES sources(id),
 path TEXT NOT NULL,PRIMARY KEY(artifact_id,source_id,path));
CREATE TABLE IF NOT EXISTS features(kind TEXT NOT NULL,hash TEXT NOT NULL,artifact_id INTEGER REFERENCES artifacts(id),
 PRIMARY KEY(kind,hash,artifact_id));
CREATE INDEX IF NOT EXISTS canonical_idx ON artifacts(canonical);
CREATE INDEX IF NOT EXISTS shape_idx ON artifacts(shape);
CREATE INDEX IF NOT EXISTS origins_source_idx ON origins(source_id);
CREATE TABLE IF NOT EXISTS advanced_fingerprints(artifact_id INTEGER PRIMARY KEY REFERENCES artifacts(id),metadata TEXT NOT NULL);
"""


class Database:
    def __init__(self, path, write=False):
        self.path = Path(path)
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.path), timeout=30)
            self.conn.executescript(SCHEMA)
            self.conn.execute("INSERT OR IGNORE INTO metadata VALUES('schema_version','2')")
            self.conn.commit()
            version = self.conn.execute(
                "SELECT value FROM metadata WHERE key='schema_version'"
            ).fetchone()
            if version and version[0] == "1":
                # Keep artifact/origin IDs intact; foreign keys still name sources.
                self.conn.execute("PRAGMA foreign_keys=OFF")
                try:
                    with self.conn:
                        self.conn.execute(
                            "CREATE TABLE sources_v2(id TEXT PRIMARY KEY,game TEXT NOT NULL CHECK(game IN ('uno','bluff','chess','llm')),label TEXT NOT NULL,url TEXT NOT NULL,license TEXT NOT NULL,category TEXT NOT NULL,details TEXT NOT NULL)"
                        )
                        self.conn.execute("INSERT INTO sources_v2 SELECT * FROM sources")
                        self.conn.execute("DROP TABLE sources")
                        self.conn.execute("ALTER TABLE sources_v2 RENAME TO sources")
                        self.conn.execute(
                            "UPDATE metadata SET value='2' WHERE key='schema_version'"
                        )
                finally:
                    self.conn.execute("PRAGMA foreign_keys=ON")
        else:
            if not self.path.is_file():
                raise ValueError("reference database does not exist")
            self.conn = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA trusted_schema=OFF")
        if not write:
            self.conn.execute("PRAGMA query_only=ON")
        version = self.conn.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()
        if not version or version[0] not in ("1", "2"):
            raise ValueError("unsupported database schema")
        self.schema_version = int(version[0])
        self.has_advanced = bool(
            self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='advanced_fingerprints'"
            ).fetchone()
        )

    def close(self):
        self.conn.close()

    def add(self, fingerprints, source):
        required = ("id", "game", "label")
        if any(not source.get(k) for k in required):
            raise ValueError("source requires id, game, and label")
        if source["game"] not in ("uno", "bluff", "chess", "llm"):
            raise ValueError("game must be uno, bluff, chess or llm")
        with self.conn:
            previous = self.conn.execute(
                "SELECT * FROM sources WHERE id=?", (source["id"],)
            ).fetchone()
            if previous and previous["game"] != source["game"]:
                raise ValueError("source ID already belongs to another game")
            self.conn.execute(
                "INSERT OR REPLACE INTO sources VALUES(?,?,?,?,?,?,?)",
                (
                    source["id"],
                    source["game"],
                    source["label"],
                    source.get("url", ""),
                    source.get("license", "unknown"),
                    source.get("category", "local_reference"),
                    json.dumps(source.get("details", {})),
                ),
            )
            for fp in fingerprints:
                self.conn.execute(
                    "INSERT OR IGNORE INTO artifacts(sha256,size,kind,canonical,shape,features,sketches,tensor_bytes) VALUES(?,?,?,?,?,?,?,?)",
                    (
                        fp.sha256,
                        fp.size,
                        fp.kind,
                        fp.canonical,
                        fp.shape,
                        json.dumps(fp.features),
                        json.dumps(fp.sketches),
                        fp.tensor_bytes,
                    ),
                )
                aid = self.conn.execute(
                    "SELECT id FROM artifacts WHERE sha256=?", (fp.sha256,)
                ).fetchone()[0]
                if fp.advanced:
                    payload = json.dumps(fp.advanced, separators=(",", ":"), allow_nan=False)
                    if len(payload) > 2 * 1024**2:
                        raise ValueError("advanced fingerprint metadata limit exceeded")
                    self.conn.execute(
                        "INSERT OR REPLACE INTO advanced_fingerprints VALUES(?,?)", (aid, payload)
                    )
                old = self.conn.execute("SELECT * FROM artifacts WHERE id=?", (aid,)).fetchone()
                if old["size"] != fp.size:
                    raise ValueError("conflicting size for same SHA-256")
                if fp.canonical and old["canonical"] and fp.canonical != old["canonical"]:
                    raise ValueError("conflicting canonical fingerprint for same SHA-256")
                merged = json.loads(old["features"])
                for kind, hashes in fp.features.items():
                    merged[kind] = sorted(set(merged.get(kind, [])) | set(hashes))
                self.conn.execute(
                    "UPDATE artifacts SET canonical=COALESCE(canonical,?),shape=COALESCE(shape,?),features=?,sketches=?,tensor_bytes=MAX(tensor_bytes,?) WHERE id=?",
                    (
                        fp.canonical,
                        fp.shape,
                        json.dumps(merged),
                        json.dumps(fp.sketches) if fp.sketches else old["sketches"],
                        fp.tensor_bytes,
                        aid,
                    ),
                )
                self.conn.execute(
                    "INSERT OR IGNORE INTO origins VALUES(?,?,?)", (aid, source["id"], fp.path)
                )
                for kind, hashes in fp.features.items():
                    self.conn.executemany(
                        "INSERT OR IGNORE INTO features VALUES(?,?,?)",
                        ((kind, h, aid) for h in set(hashes)),
                    )
        return len(fingerprints)

    def stats(self, game=None, foss_only=False):
        predicates = []
        args = []
        if game:
            predicates.append("game IN (?,?)")
            args.extend([game, "llm"])
        if foss_only:
            predicates.append("category='foss_reference'")
        where = " WHERE " + " AND ".join(predicates) if predicates else ""
        sources = [
            dict(x)
            for x in self.conn.execute(
                "SELECT game,category,license,COUNT(*) AS count FROM sources"
                + where
                + " GROUP BY game,category,license",
                args,
            )
        ]
        n = self.conn.execute(
            "SELECT COUNT(DISTINCT artifact_id) FROM origins JOIN sources ON sources.id=origins.source_id"
            + where,
            args,
        ).fetchone()[0]
        weights = self.conn.execute(
            "SELECT COUNT(DISTINCT artifacts.id) FROM artifacts JOIN origins ON origins.artifact_id=artifacts.id JOIN sources ON sources.id=origins.source_id"
            + where
            + (" AND " if where else " WHERE ")
            + "kind IN ('weights','pytorch_archive') AND instr(origins.path,'!')=0",
            args,
        ).fetchone()[0]
        repos = self.conn.execute(
            "SELECT COUNT(DISTINCT NULLIF(url,'')) FROM sources" + where, args
        ).fetchone()[0]
        payloads = self.conn.execute(
            "SELECT COUNT(DISTINCT COALESCE(canonical,sha256)) FROM artifacts JOIN origins ON origins.artifact_id=artifacts.id JOIN sources ON sources.id=origins.source_id"
            + where
            + (" AND " if where else " WHERE ")
            + "kind IN ('weights','pytorch_archive') AND instr(origins.path,'!')=0",
            args,
        ).fetchone()[0]
        return {
            "sources": sum(x["count"] for x in sources),
            "reference_repositories": repos,
            "unique_artifacts": n,
            "unique_weight_artifacts": weights,
            "unique_weight_payload_fingerprints": payloads,
            "breakdown": sources,
        }

    def origins(self, aid, game, exclude_source=None, foss_only=False):
        sql = "SELECT sources.*,origins.path FROM origins JOIN sources ON sources.id=origins.source_id WHERE artifact_id=? AND game IN (?,?)"
        args = [aid, game, "llm"]
        if exclude_source:
            excluded = [exclude_source] if isinstance(exclude_source, str) else list(exclude_source)
            sql += " AND sources.id NOT IN (" + ",".join("?" for _ in excluded) + ")"
            args.extend(excluded)
        if foss_only:
            sql += " AND sources.category='foss_reference'"
        return [dict(x) for x in self.conn.execute(sql + " ORDER BY sources.id,origins.path", args)]

    def candidates(self, fp, kind):
        hashes = fp.features.get(kind, [])
        counts = Counter()
        for i in range(0, len(hashes), 400):
            part = hashes[i : i + 400]
            if not part:
                continue
            marks = ",".join("?" for _ in part)
            for row in self.conn.execute(
                "SELECT artifact_id,COUNT(*) FROM features WHERE kind=? AND hash IN ("
                + marks
                + ") GROUP BY artifact_id",
                [kind, *part],
            ):
                counts[row[0]] += row[1]
        # No candidate cap: an indexed search must not silently omit a valid match.
        return counts

    def check(
        self,
        path,
        game,
        exclude_source=None,
        limit=100,
        foss_only=False,
        context=None,
        image_roots=None,
        weights_only=False,
        captured_fingerprints=None,
    ):
        if game not in ("uno", "bluff", "chess", "llm"):
            raise ValueError("game must be uno, bluff, chess or llm")
        start = time.perf_counter()
        source_archive = None
        weight_scope = None
        source_capture = (
            scan_source_tar(path, game, weights_only)
            if captured_fingerprints is None and image_path(path)
            else None
        )
        if captured_fingerprints is not None:
            fps = captured_fingerprints
            contract = None
            docker = None
        elif source_capture:
            if context or image_roots is not None:
                raise ValueError("--context/--image-root are not applicable to a source TAR")
            fps, contract, docker, source_archive = source_capture
            if weights_only:
                weight_scope = source_archive["weight_scope"]
        elif image_path(path):
            if context:
                raise ValueError("--context is for Dockerfiles, not saved images")
            fps, docker = scan_image(path, image_roots, weights_only)
            contract = None
            if weights_only:
                weight_scope = {
                    "mode": "weights_only",
                    "selected_model_files": sorted(
                        {f.path.split("!")[0] + "!" + f.path.split("!")[1] for f in fps}
                    ),
                    "warnings": [],
                }
            for manifest in docker["submission_manifests"]:
                data = manifest["data"]
                if not isinstance(data, dict):
                    continue
                for key in ("game", "protocol", "model_id"):
                    if data.get(key) is not None and not isinstance(data[key], str):
                        raise ValueError(key + " must be a string")
                if str(data.get("protocol", "")).startswith("chess.") and game not in {
                    "chess",
                    "llm",
                }:
                    raise ValueError("Chess SDK submission requires --game chess or llm")
                expected = {
                    "triad-uno-v1": "uno",
                    "triad-bluff-v1": "bluff",
                    "triad-chess-v1": "chess",
                }.get(data.get("game"))
                if game == "llm" and expected == "chess":
                    expected = "llm"
                if expected and expected != game:
                    raise ValueError("SDK manifest game differs from --game")
        else:
            if image_roots is not None:
                raise ValueError("--image-root requires a saved .tar image")
            if weights_only:
                if context:
                    raise ValueError(
                        "--context is for legacy code/build-context inspection, not weights-only mode"
                    )
                from .weights import scan_weight_files

                scan_target = Path(path)
                docker = None
                contract = contract_info(scan_target, game)
                fps, weight_scope = scan_weight_files(scan_target, contract)
            else:
                scan_target, docker = docker_info(path, context)
                contract = contract_info(scan_target, game)
                fps = scan(scan_target)

        bases = {}  # Catalog identities cannot waive organizer submission rules.
        matches = []
        warnings = []
        exempt = []
        exempt_bases = []
        approved = starter_hashes(game)
        if weight_scope:
            warnings.extend(weight_scope["warnings"])
        if weights_only and not fps:
            warnings.append("No model-weight payloads found; source code is not compared")
        if docker and docker["inspection"] == "saved_image_final_filesystem":
            warnings.extend(docker["warnings"])
            if docker["uninspected_regular_files"]:
                warnings.append(
                    "Image comparison covers selected roots only; other image files were not inspected"
                )
        elif docker and not weights_only:
            warnings.append(
                "Docker build was not executed; final image weights/content are unverified"
            )
            if docker["inspection"] == "recipe_only":
                warnings.append(
                    "Only a Dockerfile was inspected; supply its build folder with --context or check a folder/ZIP"
                )
            else:
                warnings.append(
                    "Build-context evidence can include files excluded by .dockerignore or unused by the final image"
                )
        if (
            not weights_only
            and contract
            and contract["game"] == "triad-uno-v1"
            and contract["declared_models"] == []
        ):
            warnings.append(
                "UNO manifest declares no model files; static inspection does not establish ML compliance"
            )
        stats = self.stats(game, foss_only)
        llm_coverage = self.llm_coverage(foss_only)
        if llm_coverage["exact_only_artifacts"]:
            warnings.append(
                str(llm_coverage["exact_only_artifacts"])
                + " LLM references have exact-byte fingerprints only; repacking or changing their weights can escape these references"
            )
        if stats["sources"] == 0:
            warnings.append("No reference sources indexed for this game")
        for fp in fps:
            is_lora = (
                (game in {"chess", "llm"} and bool(fp.features.get("llm_lora_block")))
                or "adapter" in Path(fp.path).name.lower()
                or any("lora_" in row.get("name", "").lower() for row in fp.sketches)
            )
            if fp.sha256 in bases:
                exempt_bases.append(
                    {
                        "path": fp.path,
                        "sha256": fp.sha256,
                        "model": bases[fp.sha256],
                        "reason": "Exact organizer-approved frozen chess base; trainable adapter weights are compared separately",
                    }
                )
                continue
            warnings.extend(fp.path + ": " + x for x in fp.issues)
            if fp.kind == "source" and fp.sha256 in approved:
                exempt.append(
                    {
                        "path": fp.path,
                        "sha256": fp.sha256,
                        "reason": "exact supplied SDK starter source",
                    }
                )
                continue

            def emit(row, method, evidence, fp=fp):
                if weights_only and row["kind"] not in {
                    "weights",
                    "pytorch_archive",
                    "pytorch_storage",
                    "llm_sample_reference",
                }:
                    return
                if row["kind"] == "llm_sample_reference" and method not in {
                    "sampled_llm_tensor_overlap",
                    "sampled_lora_rank_overlap",
                }:
                    return
                origins = self.origins(row["id"], game, exclude_source, foss_only)
                if weights_only:
                    origins = [
                        o
                        for o in origins
                        if not ("!" in o["path"] and o["path"].endswith("/data.pkl"))
                    ]
                if origins:
                    matches.append(
                        {
                            "submitted_path": fp.path,
                            "reference_sha256": row["sha256"]
                            if row["kind"] != "llm_sample_reference"
                            else None,
                            "method": method,
                            "evidence": evidence,
                            "references": origins,
                        }
                    )

            exact = self.conn.execute(
                "SELECT * FROM artifacts WHERE sha256=?", (fp.sha256,)
            ).fetchone()
            if exact and (fp.size >= 256 or (weights_only and fp.size > 0)):
                emit(exact, "exact_bytes", {"sha256": fp.sha256, "size": fp.size})
            if fp.canonical:
                for row in self.conn.execute(
                    "SELECT * FROM artifacts WHERE canonical=? AND sha256!=?",
                    (fp.canonical, fp.sha256),
                ):
                    if fp.kind == "pytorch_archive" and row["kind"] == "pytorch_archive":
                        emit(
                            row,
                            "same_pytorch_storage",
                            {
                                "meaning": "same multiset of large raw storage buffers; pickle metadata not compared"
                            },
                        )
                    elif (fp.tensor_bytes >= 512 and row["tensor_bytes"] >= 512) or (
                        weights_only and fp.tensor_bytes > 0 and row["tensor_bytes"] > 0
                    ):
                        emit(
                            row,
                            "same_tensor_values",
                            {
                                "tensor_bytes": fp.tensor_bytes,
                                "meaning": "same multiset of dtype, shape, and tensor bytes; names ignored",
                            },
                        )
            for kind, minimum in [
                ("source", 15),
                ("block", 3),
                ("tensor", 1),
                ("storage", 2),
                ("llm_prefix", 4),
                ("llm_lora_block", 4),
                ("numeric_value", 1),
                ("flat_numeric_value", 1),
                ("matrix_orientation", 1),
            ]:
                if kind == "llm_lora_block" or (is_lora and kind == "llm_prefix"):
                    continue
                query_set = set(fp.features.get(kind, []))
                for aid, shared in self.candidates(fp, kind).items():
                    if shared < minimum:
                        continue
                    row = self.conn.execute("SELECT * FROM artifacts WHERE id=?", (aid,)).fetchone()
                    if row["sha256"] == fp.sha256:
                        continue
                    ref_set = set(json.loads(row["features"]).get(kind, []))
                    if not ref_set:
                        continue
                    containment = shared / min(len(query_set), len(ref_set))
                    jaccard = shared / len(query_set | ref_set)
                    if kind == "source" and containment >= 0.8:
                        emit(
                            row,
                            "source_similarity",
                            {
                                "shared_fingerprints": shared,
                                "containment": round(containment, 6),
                                "jaccard": round(jaccard, 6),
                                "meaning": "normalized source tokens; shared APIs/boilerplate can match",
                            },
                        )
                    elif kind == "block":
                        emit(
                            row,
                            "shared_binary_blocks",
                            {
                                "shared_blocks": shared,
                                "block_bytes": 65536,
                                "containment": round(containment, 6),
                            },
                        )
                    elif kind in ("tensor", "storage"):
                        emit(
                            row,
                            "shared_" + kind,
                            {
                                "shared_count": shared,
                                "containment": round(containment, 6),
                                "meaning": "partial payload reuse; initialization/shared bases can match",
                            },
                        )
                    elif kind in ("numeric_value", "flat_numeric_value", "matrix_orientation"):
                        method = {
                            "numeric_value": "same_numeric_values",
                            "flat_numeric_value": "same_flat_numeric_values",
                            "matrix_orientation": "same_matrix_values_up_to_transpose",
                        }[kind]
                        emit(
                            row,
                            method,
                            {
                                "shared_informative_tensors": shared,
                                "submitted_informative_tensors": len(query_set),
                                "reference_informative_tensors": len(ref_set),
                                "meaning": "Exact informative finite numeric values after lossless float64 conversion. This is tensor-level identity evidence, not whole-model equality; flattened/orientation evidence does not establish loader semantics.",
                            },
                        )
                    elif (
                        kind == "llm_prefix" and len(ref_set) >= 4 and shared / len(ref_set) >= 0.95
                    ):
                        emit(
                            row,
                            "sampled_llm_tensor_overlap",
                            {
                                "matched_tensor_prefixes": shared,
                                "reference_tensor_prefixes": len(ref_set),
                                "prefix_values_per_tensor": 256,
                                "reference_sample_fingerprint_sha256": row["sha256"]
                                if row["kind"] == "llm_sample_reference"
                                else None,
                                "meaning": "Identical informative numeric prefixes with equal shapes/dtypes, ignoring names. Remaining tensor bytes are unverified; shared initialization/base tensors can explain evidence.",
                            },
                        )
                    elif (
                        kind == "llm_lora_block"
                        and len(ref_set) >= 4
                        and shared / len(ref_set) >= 0.95
                    ):
                        emit(
                            row,
                            "sampled_lora_rank_overlap",
                            {
                                "matched_factor_samples": shared,
                                "reference_factor_samples": len(ref_set),
                                "values_per_factor": 64,
                                "reference_sample_fingerprint_sha256": row["sha256"]
                                if row["kind"] == "llm_sample_reference"
                                else None,
                                "meaning": "Retained LoRA-shaped factor samples match with the small rank dimension ignored; detects leading-factor rank trimming/extension. Full matrices/effective deltas are unverified. Common initialization can explain evidence.",
                            },
                        )
            if fp.advanced and self.has_advanced:
                from .advanced import compare_products

                for aid in self.candidates(fp, "lora_product_shape"):
                    row = self.conn.execute("SELECT * FROM artifacts WHERE id=?", (aid,)).fetchone()
                    if row["sha256"] == fp.sha256 or not self.origins(
                        aid, game, exclude_source, foss_only
                    ):
                        continue
                    metadata = self.conn.execute(
                        "SELECT metadata FROM advanced_fingerprints WHERE artifact_id=?", (aid,)
                    ).fetchone()
                    if metadata:
                        score = compare_products(fp.advanced, json.loads(metadata[0]))
                        if score:
                            emit(row, "sampled_lora_product_similarity", score)
            if fp.shape and fp.sketches and not is_lora:
                for row in self.conn.execute(
                    "SELECT * FROM artifacts WHERE shape=? AND sha256!=?", (fp.shape, fp.sha256)
                ):
                    if row["canonical"] == fp.canonical:
                        continue
                    if not self.origins(row["id"], game, exclude_source, foss_only):
                        continue
                    score = sample_similarity(fp.sketches, json.loads(row["sketches"]))
                    if (
                        score is not None
                        and score["relative_l2_after_scale"] <= 0.01
                        and abs(score["cosine"]) >= 0.999
                    ):
                        emit(row, "sampled_weight_similarity", score)
                    elif score is None:
                        score = unordered_sample_similarity(
                            fp.sketches, json.loads(row["sketches"])
                        )
                        if score is not None:
                            emit(row, "sampled_tensor_similarity_ignoring_names", score)
        total = len(matches)
        matches.sort(
            key=lambda x: (
                0 if x["method"] == "exact_bytes" else 1,
                x["submitted_path"],
                x["reference_sha256"] or "",
                x["method"],
            )
        )
        inspection_complete = all(
            f.complete
            for f in fps
            if f.sha256 not in bases
            and (f.kind in ("source", "weights", "archive", "pytorch_archive") or f.issues)
        ) and not (weight_scope and weight_scope["warnings"])
        meaningful = any(
            f.kind in ("source", "weights", "pytorch_archive")
            and f.sha256 not in approved
            and f.sha256 not in bases
            for f in fps
        )
        image_issue = docker and (
            docker.get("warnings")
            if weights_only
            else (docker["inspection"] != "saved_image_final_filesystem" or docker["warnings"])
        )
        status = (
            "review_required"
            if matches
            else (
                "no_match_in_index"
                if inspection_complete and meaningful and stats["sources"] and not image_issue
                else "inconclusive"
            )
        )
        from .evidence import annotate_match

        matches = [annotate_match(m) for m in matches]
        return {
            "schema_version": 1,
            "status": status,
            "game": game,
            "submission": str(Path(path).resolve()),
            "plagiarism_verdict": None,
            "reference_scope": "foss_only" if foss_only else "all_indexed",
            "comparison_mode": "weights_only" if weights_only else "code_and_weights",
            "weight_scope": weight_scope,
            "sdk_contract": contract,
            "exempt_sdk_source": exempt,
            "exempt_base_weights": exempt_bases,
            "source_archive": source_archive,
            "docker_context": docker,
            "matches": matches[:limit],
            "match_count": total,
            "matches_truncated": total > limit,
            "artifact_inventory": [
                {
                    "path": f.path,
                    "sha256": f.sha256,
                    "bytes": f.size,
                    "kind": f.kind,
                    "tensor_bytes": f.tensor_bytes,
                    "numeric_inspection_complete": f.complete,
                    "advanced_lora_modules": len(f.advanced.get("lora_products", [])),
                }
                for f in fps
            ],
            "coverage": {
                "inspected_artifacts": len(fps),
                "tensor_inspection_complete": inspection_complete,
                "database": stats,
                "llm_references": llm_coverage,
                "originality_established": False,
                "known_evasion_limits": [
                    "Some representation changes and edits targeting deterministic samples still escape comparison, especially against sampled-only references. Bounded unscaled LoRA-product screening does not establish full loader/config equivalence.",
                    "Runtime decryption, decompression, downloading or reconstruction of weights is outside static weight inspection.",
                ],
                "scope": "indexed references only; no match does not prove originality",
            },
            "warnings": sorted(set(warnings)),
            "elapsed_seconds": round(time.perf_counter() - start, 6),
        }

    def llm_coverage(self, foss_only=False):
        where = "sources.game='llm'" + (
            " AND sources.category='foss_reference'" if foss_only else ""
        )
        row = self.conn.execute(
            "SELECT COUNT(DISTINCT artifacts.id),COUNT(DISTINCT CASE WHEN canonical IS NOT NULL THEN artifacts.id END),COUNT(DISTINCT CASE WHEN canonical IS NULL AND EXISTS(SELECT 1 FROM features WHERE features.artifact_id=artifacts.id AND kind='llm_prefix') THEN artifacts.id END) FROM artifacts JOIN origins ON origins.artifact_id=artifacts.id JOIN sources ON sources.id=origins.source_id WHERE "
            + where
        ).fetchone()
        return {
            "unique_artifacts": row[0],
            "full_tensor_artifacts": row[1],
            "sampled_tensor_artifacts": row[2],
            "exact_only_artifacts": row[0] - row[1] - row[2],
            "scope": "Public LLM references are compared alongside the selected game. Sampled prefix evidence is distinct from full tensor equality.",
        }


def sample_similarity(left, right):
    if not left or len(left) != len(right):
        return None
    # Preserve names for approximate matching to avoid permutation-induced false similarity.
    a = sorted(left, key=lambda r: r["name"])
    b = sorted(right, key=lambda r: r["name"])
    if any(
        (x["name"], x["dtype"], x["shape"]) != (y["name"], y["dtype"], y["shape"])
        for x, y in zip(a, b, strict=False)
    ):
        return None
    import math

    values = [v for rows in (a, b) for row in rows for v in row["sample"]]
    if not values or not all(math.isfinite(v) for v in values):
        return None
    scale = max(abs(v) for v in values)
    if not scale:
        return None
    delta = aa = bb = dot = 0.0
    samples = 0
    for x, y in zip(a, b, strict=False):
        if len(x["sample"]) != len(y["sample"]):
            return None
        for u, v in zip(x["sample"], y["sample"], strict=False):
            u /= scale
            v /= scale
            delta += (u - v) ** 2
            aa += u * u
            bb += v * v
            dot += u * v
            samples += 1
    if not aa or not bb:
        return None
    return {
        "relative_l2": (delta / max(aa, bb)) ** 0.5,
        "cosine": dot / (aa * bb) ** 0.5,
        "sampled_values": samples,
        "best_scale": dot / aa,
        "relative_l2_after_scale": max(0.0, bb - dot * dot / aa) ** 0.5 / bb**0.5,
        "meaning": "deterministic sampled values; review evidence, not full-weight equivalence",
    }


def unordered_sample_similarity(left, right):
    """Conservative one-to-one full-reference sketch pairing despite tensor renames."""
    if len(left) < 2 or len(left) != len(right) or len(left) > 128:
        return None
    edges = []
    scores = {}
    for i, a in enumerate(left):
        candidates = []
        for j, b in enumerate(right):
            if (a["dtype"], a["shape"]) != (b["dtype"], b["shape"]):
                continue
            score = sample_similarity([{**a, "name": "tensor"}], [{**b, "name": "tensor"}])
            if (
                score is not None
                and score["relative_l2_after_scale"] <= 0.01
                and abs(score["cosine"]) >= 0.999
            ):
                candidates.append(j)
                scores[i, j] = score
        if not candidates:
            return None
        edges.append(candidates)
    # Bipartite matching prevents a single copied tensor matching many references.
    assigned = {}

    def assign(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or assign(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    for i in sorted(range(len(left)), key=lambda i: len(edges[i])):
        if not assign(i, set()):
            return None
    selected = [scores[i, j] for j, i in assigned.items()]
    return {
        "matched_tensors": len(selected),
        "maximum_tensor_relative_l2": max(s["relative_l2"] for s in selected),
        "minimum_tensor_cosine": min(s["cosine"] for s in selected),
        "sampled_values": sum(s["sampled_values"] for s in selected),
        "meaning": "One-to-one informative tensor sample pairing by shape/dtype, ignoring names; each pair meets the existing 1%/0.999 thresholds. Unexamined values are unverified.",
    }
