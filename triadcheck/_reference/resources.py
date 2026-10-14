"""Share CHROMA's existing corpus in the merged distribution; standalone fallback."""

from importlib.resources import files
from pathlib import Path


def data_path(name):
    local = Path(__file__).parent / "data" / name
    if local.is_file():
        return local
    return Path(str(files("chroma_guard").joinpath("data", name)))
