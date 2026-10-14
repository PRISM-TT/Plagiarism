import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from triadcheck.core import DEFAULTS, Entry, Report, merge


@pytest.fixture
def cfg():
    return merge(
        DEFAULTS,
        {
            "adapter": {"rank": 31},
            "models": {
                "demo": {
                    "repo": "offline/serving",
                    "model_id_aliases": ["demo-id"],
                    "base_model_name_or_path": ["offline/base"],
                }
            },
            "code": {"workers": 1},
        },
    )


@pytest.fixture
def factors():
    rng = np.random.default_rng(42)
    return {
        f"base_model.model.layers.{layer}.self_attn.q_proj.lora_{side}.weight": rng.normal(
            size=(31, 96) if side == "A" else (96, 31)
        ).astype("float32")
        for layer in range(3)
        for side in ("A", "B")
    }


@pytest.fixture
def make_adapter(tmp_path):
    def create(team, tensors, rank=31, alpha=31, extra=None):
        root = tmp_path / "submissions" / team / "chess"
        directory = root / "assets" / "adapter"
        directory.mkdir(parents=True, exist_ok=True)
        save_file(
            {key: np.ascontiguousarray(value) for key, value in tensors.items()},
            directory / "adapter_model.safetensors",
        )
        config = {
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": alpha,
            "target_modules": ["q_proj"],
            "base_model_name_or_path": "offline/base",
        }
        config.update(extra or {})
        (directory / "adapter_config.json").write_text(json.dumps(config))
        (root / "submission.json").write_text(
            json.dumps(
                {
                    "protocol": "test",
                    "model_id": "demo-id",
                    "adapter": "assets/adapter",
                    "harness_config": {},
                }
            )
        )
        return Entry(team, "chess", root)

    return create


@pytest.fixture
def report():
    return Report()
