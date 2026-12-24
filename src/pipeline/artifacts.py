"""Lossless FLOAT masters, matched listening copies, offline-only scoring."""
import csv
from pathlib import Path
import numpy as np
import soundfile as sf
from .adapters import offline_scores
from .bridge import source
from .config import METHODS, SCOPE
from .contracts import mono
from .paths import HOME, require, sha
from .runtime import write_json

TARGET = "target_image_M3"


def read_wav(path, n, subtype="FLOAT"):
    info = sf.info(path)
    require(info.samplerate == 16000 and info.channels == 1 and info.frames == n and
            info.subtype == subtype and info.format == "WAV", f"WAV contract failed: {path}")
    return mono(sf.read(path, dtype="float32")[0], n)


def save_outputs(folder, waves, target, info, cfg):
    sid, n = info["sample_id"], info["valid_length"]
    raw = {**waves, TARGET: target}
    for name, y in raw.items():
        require(name in METHODS or name == TARGET, f"Unknown method: {name}")
        mono(y, n)
    for name in ("float", "listening", "figures"):
        (folder / name).mkdir()
    masters, files = {}, {}
    for name, y in raw.items():
        filename = f"{sid}_{name.removesuffix('_Covariance')}.wav"
        path = folder / "float" / filename
        sf.write(path, y, info["fs"], subtype="FLOAT")
        masters[name] = read_wav(path, n)
        require(np.array_equal(masters[name], y.astype(np.float32)), f"FLOAT round-trip: {name}")
        files[name] = dict(master="float/"+filename, listening="listening/"+filename,
                           frames=n, sample_rate=16000, channels=1, peak=float(np.max(abs(masters[name]))))
    peak = max(item["peak"] for item in files.values())
    gain = min(1., 0.95/max(peak, 1e-12))
    for name, y in masters.items():
        path = folder / files[name]["listening"]
        sf.write(path, y * gain, 16000, subtype="PCM_16")
        playback = read_wav(path, n, "PCM_16")
        require(np.max(abs(playback-y*gain)) <= 1/32768+1e-7, f"PCM gain mismatch: {name}")
    audio = dict(sample_id=sid, common_gain=gain, master_subtype="FLOAT",
                 listening_subtype="PCM_16", reference_only=TARGET, files=files)
    write_json(folder / "audio_metadata.json", audio)
    from .plots import render
    render(folder / "figures", masters, source(cfg, "stft"), info)
    return audio


def evaluate(folder, sample, audio, records, cfg):
    sid = sample.details["sample_id"]
    n = len(sample.mixture)
    waves = {key: read_wav(folder / meta["master"], n) for key, meta in audio["files"].items()}
    target = waves.pop(TARGET)
    require(np.array_equal(target, sample.target), "M3 reference mismatch")
    scores = offline_scores(waves, target, sample.mask, cfg)
    rows = []
    for method in METHODS:
        report = records[method]
        score, gain = scores.get(method, ("", ""))
        rows.append(dict(sample_id=sid, split="val", method=method, status=report["status"],
                         failure_reason=report.get("error_message", ""), role=report["role"],
                         reference=TARGET, mask="active_mask", active_samples=int(sample.mask.sum()),
                         sisdr_db=score, sisdri_vs_M3_db=gain, scope=SCOPE))
    with (folder / "pipeline_metrics.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def manifest(folder, paths):
    inputs = {k: dict(path=str(p), sha256=sha(p)) for k, p in paths.items() if p.is_file()}
    code = {p.relative_to(HOME).as_posix(): sha(p) for group in ("src", "scripts", "tests")
            for p in sorted((HOME / group).rglob("*.py"))}
    outputs = {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*"))
               if p.is_file() and p.name != "hash_manifest.json"}
    write_json(folder / "hash_manifest.json", dict(algorithm="SHA256", inputs=inputs,
               chapter8_code=code, artifacts=outputs, self_excluded=True))
