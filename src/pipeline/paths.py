import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

HOME = Path(__file__).resolve().parents[2]
DIRS = {"chapter1_stft", "chapter2_rir", "chapter3_data", "chapter4_code",
        "chapter5_code", "chapter6_code"}
FILES = {"chapter3_loader", "chapter3_config", "chapter4_config", "chapter5_config",
         "chapter6_config", "chapter6_checkpoint", "chapter6_feature_stats",
         "chapter6_freeze_record", "chapter7_audit"}
DERIVED = {
    "stft": ("chapter1_stft", "stft.py"),
    "simulation": ("chapter2_rir", "simulation_metadata.json"),
    "estimator": ("chapter4_code", "src/doa/doa_estimator.py"),
    "gcc": ("chapter4_code", "src/doa/gcc_phat.py"),
    "core": ("chapter5_code", "src/beamforming/core.py"),
    "model": ("chapter6_code", "src/crn.py"),
    "features": ("chapter6_code", "src/features.py"),
    "evaluation": ("chapter6_code", "scripts/evaluate.py"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_file(path):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with path.open("rb") as stream:
        stream.read(1)
    return path


def resolve_paths(cfg, config_path):
    project = Path(cfg["project"]["root"]).expanduser()
    root = (config_path.parent / project).resolve(strict=True)
    require(root.is_dir(), f"project.root must be a directory: {root}")
    entries = cfg["paths"]
    require(set(entries) == DIRS | FILES | {"output_root"}, "Missing or unexpected paths")
    paths = {"project_root": root, "pipeline_config": config_path}
    for key, value in entries.items():
        path = (root / value).resolve()
        require(not Path(value).is_absolute() and path.is_relative_to(root), f"Unsafe {key}: {path}")
        if key == "output_root":
            allowed = HOME / "outputs"
            require(path.is_relative_to(allowed) and allowed.resolve() == allowed,
                    f"Refusing output outside Chapter8_Code/outputs: {path}")
            path.mkdir(exist_ok=True, parents=True)
            with NamedTemporaryFile(dir=path):
                pass
        elif key in DIRS:
            require(path.is_dir() and os.access(path, os.R_OK), f"Unreadable directory: {path}")
        else:
            check_file(path)
        paths[key] = path
    for key, (parent, rel) in DERIVED.items():
        paths[key] = check_file(paths[parent] / rel)
    paths["manifest"] = check_file(paths["chapter3_data"] / cfg["data"]["manifest"])
    return paths
