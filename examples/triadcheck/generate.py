"""Generate tiny synthetic weights, offline. Optionally initialize example Git repos."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--git", action="store_true", help="Initialize only example repos lacking .git"
    )
    args = parser.parse_args()
    root = Path(__file__).parent / "submissions"
    rng = np.random.default_rng(2026)
    original = {}
    for layer in range(3):
        prefix = f"base_model.model.layers.{layer}.self_attn.q_proj"
        original[prefix + ".lora_A.weight"] = rng.normal(size=(31, 64)).astype("float32")
        original[prefix + ".lora_B.weight"] = rng.normal(size=(64, 31)).astype("float32")
    for team in ("amber", "azure", "coral"):
        directory = root / team / "chess" / "assets" / "adapter"
        directory.mkdir(parents=True, exist_ok=True)
        tensors = (
            original
            if team != "coral"
            else {k: rng.normal(size=v.shape).astype("float32") for k, v in original.items()}
        )
        save_file(tensors, directory / "adapter_model.safetensors")
        (directory / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": 31,
                    "lora_alpha": 31,
                    "target_modules": ["q_proj"],
                    "base_model_name_or_path": "offline/demo-base",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    (root / "coral" / "chess" / "opening.bin").write_bytes(bytes(32))
    weights = rng.normal(size=(64, 64)).astype("float32")
    np.savez(root / "amber" / "uno" / "weights.npz", policy=weights)
    np.savez(root / "azure" / "bluff" / "weights.npz", policy=weights * 2)
    if args.git:
        env = {
            **os.environ,
            "GIT_AUTHOR_DATE": "2026-10-14T14:00:00+05:30",
            "GIT_COMMITTER_DATE": "2026-10-14T14:00:00+05:30",
        }
        for repo in sorted(root.glob("*/*")):
            if not repo.is_dir() or (repo / ".git").exists():
                continue
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "-c",
                    "user.name=Demo",
                    "-c",
                    "user.email=demo@example.invalid",
                    "commit",
                    "-m",
                    "Synthetic demo",
                ],
                check=True,
                capture_output=True,
                env=env,
            )
    print(f"Generated offline demonstration at {root}")


if __name__ == "__main__":
    main()
