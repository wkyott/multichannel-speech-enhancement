"""Chapter 3 validation input; offline arrays are never passed to inference."""
import csv
from dataclasses import dataclass
from pathlib import PureWindowsPath
import re
import numpy as np
from .bridge import source
from .config import ORDER, read_json
from .paths import require, sha


@dataclass(frozen=True)
class Sample:
    mixture: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    details: dict
    files: dict


def select(cfg):
    sid = cfg.raw["run"]["sample_id"]
    with cfg.paths["manifest"].open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if sid is None and row["split"] != "val":
                continue
            if sid is not None and sid != row["sample_id"]:
                continue
            require(row["split"] == "val", "Only a validation sample is permitted")
            require(re.fullmatch(r"mvp_[0-9]{4}", row["sample_id"]), "Invalid sample_id")
            return row
    raise ValueError(f"No matching validation row for {sid!r}")


def mono(y, n):
    require(y.shape == (n,) and y.dtype.kind == "f" and np.isfinite(y).all(),
            f"Expected finite real [{n}], got {y.shape} {y.dtype}")
    return y


def validate_arrays(mix, target, noise, mask, n):
    require(n > 0, "Empty sample")
    for key, x in (("mixture", mix), ("target_image", target), ("total_noise", noise)):
        require(x.shape == (n, 6) and x.dtype == np.float32 and np.isfinite(x).all(),
                f"{key}: expected finite float32 [{n},6], got {x.shape} {x.dtype}")
    require(mask.shape == (n,) and mask.dtype == np.bool_, "active_mask must be bool [T]")
    error = float(np.max(np.abs(mix.astype(np.float64) - target - noise)))
    require(error <= 1e-5, f"mixture additivity error {error}")
    return error


def check_meta(row, meta):
    require(row["split"] == meta["split"] == "val", "Validation only")
    for k in ("sample_id", "speaker_id", "utterance_id", "source_audio_path"):
        require(row[k] == meta[k], f"Manifest mismatch: {k}")
    for k in ("rt60_target", "snr_target_db", "snr_measured_db", "alpha", "beta", "valid_length", "noise_seed"):
        require(float(row[k]) == meta[k], f"Manifest mismatch: {k}")
    for k, value in dict(fs=16000, num_mics=6, rir_global_delay_samples=40,
                         target_azimuth=0, interferer_azimuth=50,
                         rir_source_indices={"target": 0, "interferer": 1}).items():
        require(meta[k] == value, f"Invalid {k}")
    require(meta.get("channel_order", ORDER) == ORDER, "Invalid channel_order")
    require(meta["rt60_target"] in (0.2, 0.4, 0.6), "Unknown RIR")


def load_sample(cfg, row):
    sid = row["sample_id"]
    require(row["split"] == "val" and re.fullmatch(r"mvp_[0-9]{4}", sid), "Validation only")
    p, data = cfg.paths, cfg.raw["data"]
    path = p["chapter3_data"] / sid
    metadata = path.with_suffix(data["metadata_suffix"])
    npz = path.with_suffix(".npz")
    meta = read_json(metadata)
    check_meta(row, meta)
    require(sha(p["chapter3_config"]) == meta["config_hash"], "Chapter 3 config changed")
    n = int(row["valid_length"])
    with np.load(npz, allow_pickle=False) as z:
        mix, target, noise, mask = [z[data[key + "_key"]] for key in ("mixture", "target", "noise", "active_mask")]
        require(z["valid_length"].shape == () and z["valid_length"].item() == n, "NPZ valid_length")
        err = validate_arrays(mix, target, noise, mask, n)
        valid = np.stack([z["target_valid_lengths"], z["interferer_valid_lengths"]], axis=1)
    rt = meta["rt60_target"]
    rir = p["chapter2_rir"] / f"rir_{rt:.1f}.npz"
    require(PureWindowsPath(meta["rir_file"]).name == rir.name, "RIR name mismatch")
    _, lengths, measured, sim = source(cfg, "chapter3_loader").load_rir(p["chapter2_rir"], rt)
    scenario = next(s for s in sim["scenarios"] if s["rt60_target"] == rt)
    pos = np.array(scenario["microphones"])
    require(scenario["fs"] == 16000 and scenario["speed_m_s"] == cfg.doa["c"] and
            pos.shape == (3, 6) and np.allclose(pos[0] - pos[0].mean(), cfg.doa["mic_x_m"]) and
            np.allclose(np.diff(pos[1:], axis=1), 0), "RIR geometry / channel order mismatch")
    require(np.array_equal(lengths, meta["rir_valid_lengths"]) and
            np.allclose(measured, meta["rt60_measured"]), "RIR metadata mismatch")
    # Each full convolution has length dry_length + path_length - 1.
    require(valid.shape == (6, 2) and valid.max() == n and n >= lengths.max() and
            np.array_equal(valid, lengths + (n - lengths.max())), "Per-channel path order or length mismatch")
    details = {k: meta[k] for k in ("sample_id", "speaker_id", "utterance_id", "split", "valid_length",
               "rt60_target", "snr_target_db", "snr_measured_db", "fs", "num_mics", "rir_global_delay_samples")}
    details.update(shape=list(mix.shape), dtype=str(mix.dtype), mask_dtype=str(mask.dtype),
                   channel_order=ORDER, order_evidence="RIR geometry + per-channel convolution lengths + ch4/5",
                   reference_index=2, additivity_max_abs=err, duration_s=n / meta["fs"])
    for array in (mix, target, mask):
        array.flags.writeable = False
    return Sample(mix, target[:, 2], mask, details, dict(npz=npz, metadata=metadata, rir=rir))
