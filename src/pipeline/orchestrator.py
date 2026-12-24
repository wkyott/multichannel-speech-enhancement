"""Schedule exactly one validation row. No training or legacy runner is called."""
from pathlib import Path
import time
import numpy as np
from . import adapters, artifacts
from .config import BEAMS, METHODS, SCOPE, load_config, read_json
from .contracts import load_sample, select
from .paths import HOME, require, sha
from .runtime import Journal, failure, new_id, seed_environment, write_json


def _begin(config_path, mode):
    start = time.perf_counter()
    cfg, row, error = None, None, None
    try:
        cfg = load_config(config_path)
        row = select(cfg)
    except Exception as exc:
        error = failure(exc)
    root = cfg.paths["output_root"] if cfg else HOME / "outputs"
    require(root.resolve().is_relative_to(HOME / "outputs"), "Unsafe run folder")
    mode = mode or (cfg.raw["run"]["mode"] if cfg else "smoke")
    require(mode in ("smoke", "repeatability"), "Unknown mode")
    folder = root / new_id(mode)
    folder.mkdir(parents=True)
    (folder / "stages").mkdir()
    sid = row["sample_id"] if row else None
    journal = Journal(folder, sid)
    summary = dict(run_id=folder.name, mode=mode, sample_id=sid, split="val", scope=SCOPE,
                   run_directory=folder, config_path=Path(config_path).resolve(),
                   stages=journal.stages, branches={}, status="FAILED")
    journal.emit("CONFIG", "RUNNING")
    if error is None:
        try:
            summary["resolved_paths"] = cfg.paths.copy()
            env = seed_environment(cfg, folder.name, sid)
            summary.update(hashes=env["sha256"], device=env["device"], seed=cfg.seed)
            write_json(folder / "environment.json", env)
            (folder / "pipeline.yaml").write_bytes(cfg.paths["pipeline_config"].read_bytes())
        except Exception as exc:
            error = failure(exc)
    journal.emit("CONFIG", "FAILED" if error else "SUCCESS", elapsed_s=time.perf_counter()-start,
                 output_shape={"selected_rows": int(row is not None)}, **(error or {}))
    return cfg, row, journal, summary


def _finish(log, summary):
    log.skip_pending("Upstream prerequisite failed")
    write_json(log.folder / "pipeline_summary.json", summary)
    artifacts.manifest(log.folder, summary.get("resolved_paths", {}))
    return log.folder


def run_one(config_path, mode=None):
    cfg, row, log, s = _begin(config_path, mode)
    folder = log.folder
    if log.stages["CONFIG"]["status"] == "FAILED":
        return _finish(log, s)
    with log.stage("DATA_VALIDATION", {"manifest_rows": 1}) as event:
        sample = load_sample(cfg, row)
        s["resolved_paths"].update(sample.files)
        s["sample"] = sample.details
        mix = sample.mixture
        event.update(output_shape=dict(mixture=mix.shape, target_image=mix.shape,
                                       total_noise=mix.shape, active_mask=sample.mask.shape),
                     details=sample.details)
    if log.stages["DATA_VALIDATION"]["status"] != "SUCCESS":
        return _finish(log, s)

    waves = {"M3_reference": mix[:, 2]}
    records = s["branches"]
    records["M3_reference"] = dict(role="input_baseline", status="SUCCESS", output_shape=(len(mix),))
    with log.stage("DOA", mix.shape) as event:
        s["doa"] = adapters.estimate(mix, cfg)
        event.update(output_shape={"angle": 1 if s["doa"]["valid"] else 0}, diagnostics=s["doa"])
        if not s["doa"]["valid"]:
            event.update(status="FAILED", error_type="InvalidDOA", error_message=s["doa"]["failure_reason"])
    if "doa" not in s:
        s["doa"] = dict(valid=False, theta_hat_deg=None, failure_reason=log.stages["DOA"]["error_message"])

    with log.stage("BEAMFORMING", mix.shape) as event:
        outputs, beam_records, info = adapters.beamform(mix, s["doa"], cfg)
        waves.update(outputs)
        records.update(beam_records)
        s["beamforming"] = info
        event.update(output_shape={k: y.shape for k,y in outputs.items()}, branches=beam_records,
                     stft_shape=info["X_shape"])
        bad = [r for r in beam_records.values() if r["status"] == "FAILED"]
        if bad:
            event.update(status="FAILED", **{k: bad[0][k] for k in ("error_type","error_message","traceback")})
    for name in BEAMS:
        if name not in records:
            records[name] = dict(status="FAILED", role=cfg.raw["doa"]["oracle_label"] if "Oracle" in name
                                 else "gcc_estimated", error_message=log.stages["BEAMFORMING"]["error_message"])
        if records[name]["status"] == "SKIPPED":
            log.emit(name, "SKIPPED", input_shape=mix.shape, error_message=records[name]["error_message"])

    with log.stage("CRN", waves["M3_reference"].shape) as event:
        waves["CRN_M3"], s["crn"] = adapters.frozen_crn(mix, cfg, s["device"])
        event.update(output_shape=waves["CRN_M3"].shape, diagnostics=s["crn"])
    rec = log.stages["CRN"]
    records["CRN_M3"] = dict(role="offline_single_channel_M3", status=rec["status"],
                             output_shape=rec["output_shape"], error_message=rec["error_message"])

    with log.stage("OUTPUT", {k: y.shape for k, y in waves.items()}) as event:
        info = dict(sample.details, theta_hat_deg=s["doa"]["theta_hat_deg"])
        audio = artifacts.save_outputs(folder, waves, sample.target, info, cfg)
        s["audio"] = audio
        event.update(output_shape={"wav_per_format": len(audio["files"]), "frames": len(mix)},
                     common_gain=audio["common_gain"])
    if log.stages["OUTPUT"]["status"] != "SUCCESS":
        return _finish(log, s)
    with log.stage("EVALUATION", dict(mono=[len(mix)], mask=sample.mask.shape)) as event:
        rows = artifacts.evaluate(folder, sample, audio, records, cfg)
        event.update(output_shape={"rows": len(rows), "valid": len(waves)}, scope=SCOPE)
        s["metrics"] = rows
    complete = all(v["status"] == "SUCCESS" for v in log.stages.values())
    s["status"] = "SUCCESS" if complete and set(waves) == set(METHODS) else "PARTIAL_SUCCESS"
    return _finish(log, s)


def compare(first, second, tolerance):
    require(first.resolve() != second.resolve() and tolerance == 1e-5, "Distinct runs, frozen tolerance required")
    a, b = [read_json(folder / "pipeline_summary.json") for folder in (first, second)]
    checks = {"comparable": a["status"] == b["status"] and a["status"] in ("SUCCESS", "PARTIAL_SUCCESS"),
              "sample": a["sample_id"] == b["sample_id"] and a["split"] == b["split"] == "val",
              "frozen": a.get("hashes") == b.get("hashes"), "device": a.get("device") == b.get("device"),
              "stages": {k: v["status"] for k,v in a["stages"].items()} ==
                        {k: v["status"] for k,v in b["stages"].items()},
              "doa": a.get("doa") == b.get("doa")}
    errors = {}
    if checks["comparable"]:
        checks["method_status"] = all(a["branches"][k]["status"] == b["branches"][k]["status"] for k in METHODS)
        names_a, names_b = [set(j["audio"]["files"]) for j in (a, b)]
        expected = {k for k in METHODS if a["branches"][k]["status"] == "SUCCESS"} | {artifacts.TARGET}
        checks["same_outputs"] = names_a == names_b == expected
        ma, mb = [read_json(d / "hash_manifest.json") for d in (first, second)]
        checks["sources"] = ma["chapter8_code"] == mb["chapter8_code"] and ma["inputs"] == mb["inputs"]
        checks["length"] = a["sample"]["valid_length"] == b["sample"]["valid_length"]
        for method in sorted(names_a & names_b):
            x, y = [artifacts.read_wav(d / j["audio"]["files"][method]["master"], j["sample"]["valid_length"])
                    for d, j in ((first, a), (second, b))]
            if x.shape == y.shape:
                errors[method] = float(np.max(np.abs(x.astype(float)-y)))
        checks["waveforms"] = len(errors) == len(expected) and max(errors.values()) <= tolerance
    return dict(first=first.name, second=second.name, sample_id=a["sample_id"], checks=checks,
                execution_status=[a["status"], b["status"]],
                tolerance=tolerance, max_absolute_errors=errors, passed=all(checks.values()))
