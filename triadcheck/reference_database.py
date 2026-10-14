"""Organizer comparison policy over the shared CHROMA engine, without a copied parser."""

from dataclasses import replace
from pathlib import Path

from chroma_guard.database import Database as ChromaDatabase


class Database(ChromaDatabase):
    def __init__(self, path, write=False):
        super().__init__(path, write=write)
        self.conn.execute("PRAGMA trusted_schema=OFF")
        if not write:
            self.conn.execute("PRAGMA query_only=ON")

    def origins(self, aid, game, exclude_source=None, foss_only=False):
        excluded = (
            {exclude_source} if isinstance(exclude_source, str) else set(exclude_source or [])
        )
        rows = super().origins(aid, game, None, foss_only)
        return sorted(
            (row for row in rows if row["id"] not in excluded),
            key=lambda row: (row["id"], row["path"]),
        )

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
        # Remove factor-prefix/rank-fragment screening only from the query.
        # Whole-payload identity and partial numeric evidence remain available;
        # sampled products are base-gated in references.emit, never full deltas.
        query = None
        if captured_fingerprints is not None:
            query = []
            for fp in captured_fingerprints:
                lora = (
                    (game in {"chess", "llm"} and bool(fp.features.get("llm_lora_block")))
                    or "adapter" in Path(fp.path).name.lower()
                    or any("lora_" in row.get("name", "").lower() for row in fp.sketches)
                )
                features = {
                    key: values
                    for key, values in fp.features.items()
                    if key != "llm_lora_block" and not (lora and key == "llm_prefix")
                }
                query.append(replace(fp, features=features, sketches=[] if lora else fp.sketches))
        return super().check(
            path,
            game,
            exclude_source=exclude_source,
            limit=limit,
            foss_only=foss_only,
            context=context,
            image_roots=image_roots,
            weights_only=weights_only,
            captured_fingerprints=query,
            exempt_approved_bases=False,
            sample_compare=sample_similarity,
        )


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
        "unscaled_relative_l2": (delta / max(aa, bb)) ** 0.5,
        "relative_l2": max(0.0, bb - dot * dot / aa) ** 0.5 / bb**0.5,
        "signed_cosine": dot / (aa * bb) ** 0.5,
        "cosine": abs(dot / (aa * bb) ** 0.5),
        "sampled_values": samples,
        "best_scale": dot / aa,
        "relative_l2_after_scale": max(0.0, bb - dot * dot / aa) ** 0.5 / bb**0.5,
        "meaning": "deterministic sampled values; review evidence, not full-weight equivalence",
    }
