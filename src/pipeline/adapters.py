"""Thin wrappers around chapters 4–6. Inference APIs never accept labels or masks."""
import numpy as np
from .bridge import source
from .config import check_freeze, read_json
from .contracts import mono
from .paths import require
from .runtime import failure


def estimate(mix, cfg):
    d = source(cfg, "estimator").estimate(mix, cfg.doa)
    fields = ("valid", "theta_hat_deg", "failure_reason", "residual_samples", "pair_count",
              "boundary", "u_raw", "method", "prior_used")
    require(all(k in d for k in fields) and not d["prior_used"], "DOA contract changed")
    d = dict(d)
    for field in ("theta_hat_deg", "residual_samples", "u_raw"):
        if d[field] is not None and not np.isfinite(d[field]):
            d["valid"] = False
            d["failure_reason"] = (d["failure_reason"] or "") + f" nonfinite {field}"
            d[field] = None
    angle = d["theta_hat_deg"]
    if d["valid"] and (angle is None or abs(angle) > 90):
        d.update(valid=False, failure_reason=f"Invalid angle {angle}")
    if not d["valid"]:
        d = {**d, "theta_hat_deg": None, "failure_reason": d["failure_reason"] or "invalid DOA"}
    else:
        require(1 <= d["pair_count"] <= 15 and np.isfinite(d["residual_samples"]), "DOA diagnostics")
    return d


def covariance(core, xb, options, freq):
    ids, threshold, fallback = core.practical_frames(xb, options["low_energy_quantile"], options["min_frames"])
    R = core.covariance(xb, ids)
    require(R.shape == (len(freq), 6, 6) and np.isfinite(R).all(), "Nonfinite or malformed covariance")
    rel = np.linalg.norm(R-R.conj().swapaxes(-1, -2), axis=(1, 2)) / (np.linalg.norm(R, axis=(1, 2))+1e-30)
    require(rel.max() < 1e-10, f"Non-Hermitian R at {freq[rel.argmax()]} Hz")
    trace = np.trace(R, axis1=1, axis2=2).real
    require(trace.min() > 0, f"Zero power at {freq[trace.argmin()]} Hz; singular covariance")
    return R, dict(source="mixture_only", frames=len(ids), threshold=threshold, fallback=bool(fallback),
                   shape=R.shape, hermitian_relative_max=rel.max(),
                   min_eigenvalue=np.linalg.eigvalsh(R).min(), selected_indices=ids.tolist())


def beamform(mix, direction, cfg):
    core, st = source(cfg, "core"), source(cfg, "stft")
    settings = cfg.raw["beamforming"]
    fft = cfg.beam["stft"]
    X, meta = core.multistft(mix, st, fft["n_fft"], fft["hop_length"])
    require(X.shape == (257, meta["n_frames"], 6) and np.isfinite(X).all(), "multistft shape or values")
    recon = np.max(np.abs(st.istft(X[:, :, 2], meta) - mix[:, 2]))
    require(recon < 1e-10, f"M3 STFT reconstruction error {recon}")
    freq = np.fft.rfftfreq(fft["n_fft"], 1/cfg.doa["fs"])
    lo, hi = settings["processing_band_hz"]
    band = (freq >= lo) & (freq <= hi)
    f = freq[band]
    info = dict(X_shape=X.shape, X_dtype=str(X.dtype), meta=meta, m3_reconstruction_max_abs=recon,
                band_bins=len(f), first_last_hz=[f[0], f[-1]], outside_band="M3_passthrough")
    try:
        R, info["practical"] = covariance(core, X[band], settings["practical_covariance"], f)
    except Exception as exc:
        info["covariance_failure"] = failure(exc)
        R = None
    waves, records = {}, {}
    for name in settings["methods"]:
        oracle = "Oracle" in name
        angle = cfg.raw["doa"]["oracle_angle_deg"] if oracle else direction["theta_hat_deg"]
        rec = records[name] = dict(angle_deg=angle, role=cfg.raw["doa"]["oracle_label"] if oracle else "gcc_estimated")
        if not oracle and not direction["valid"]:
            rec.update(status="SKIPPED", error_message=direction["failure_reason"])
            continue
        if name.startswith("MVDR") and R is None:
            rec.update(status="FAILED", **info["covariance_failure"])
            continue
        try:
            a = core.steering(f, angle, cfg.doa["mic_x_m"], cfg.doa["c"])
            if name.startswith("MVDR"):
                ratio = settings["diagonal_loading_ratio"]
                wb, loaded, delta, _ = core.mvdr(R, a, ratio)
                cond = np.linalg.cond(loaded)
                require(np.all(np.isfinite(cond)) and np.all(delta > 0),
                        f"Loaded covariance at {f[cond.argmax()]} Hz: cond={cond.max()}")
                rec.update(max_loaded_condition=cond.max(), worst_frequency_hz=f[cond.argmax()],
                           loading_min=delta.min(), loading_ratio=ratio)
            else:
                wb = a / 6
            err = np.abs(np.einsum("fm,fm->f", wb.conj(), a) - 1)
            require(np.isfinite(wb).all() and err.max() <= cfg.beam["implementation"]["constraint_tolerance"],
                    f"w^H a failure at {f[err.argmax()]} Hz: {err.max()}")
            w = np.zeros((len(freq), 6), complex)
            w[:, 2] = 1
            w[band] = wb
            Y = core.apply(X, w)
            require(Y.shape == X.shape[:2] and np.isfinite(Y).all() and
                    np.array_equal(Y[~band], X[~band, :, 2]), "Spectrum or M3 passthrough mismatch")
            y = mono(st.istft(Y, meta), len(mix))
            waves[name] = y
            rec.update(status="SUCCESS", constraint_max=err.max(), w_shape=w.shape, Y_shape=Y.shape,
                       output_shape=y.shape, dtype=str(y.dtype))
        except Exception as exc:
            rec.update(status="FAILED", **failure(exc))
    return waves, records, info


def frozen_crn(mix, cfg, device):
    import torch
    hashes = check_freeze(cfg)
    require(mix.ndim == 2 and mix.shape[1] == 6, "CRN branch must originate from the six-channel mixture")
    x = mono(mix[:, 2], len(mix))
    features = source(cfg, "features")
    ck = torch.load(cfg.paths["chapter6_checkpoint"], map_location="cpu", weights_only=True)
    stats = ck["feature_stats"]
    require(ck["epoch"] == 38 and stats == read_json(cfg.paths["chapter6_feature_stats"]) and
            stats["source"] == "train mixture M3 only" and stats["std"] > 0, "Epoch or stats mismatch")
    model = source(cfg, "model").CRN()
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    require(params == 3138993 and not model.training, "Unexpected frozen model")
    with torch.inference_mode(), torch.no_grad():
        V, X, meta = features.features(x)
        vx = torch.from_numpy(((V-stats["mean"])/stats["std"])[None, None]).to(device)
        pred = model(vx)
        require(vx.shape == pred.shape == (1, 1, 257, meta["n_frames"]) and
                torch.isfinite(pred).all().item() and not pred.requires_grad, "Invalid CRN output")
        y = features.reconstruct(pred[0, 0].cpu().numpy(), X, meta, stats["mean"], stats["std"])
        report = dict(input_source="mixture[:,2]", input_shape=x.shape, tensor_shape=list(vx.shape),
                      tensor_dtype=str(vx.dtype), output_shape=y.shape, dtype=str(y.dtype),
                      epoch=ck["epoch"], parameters=params, hashes=hashes, device=device,
                      feature_stats=stats, phase="mixture_M3", training=model.training,
                      grad_enabled=torch.is_grad_enabled(), inference_mode=torch.is_inference_mode_enabled())
    return mono(y, len(x)), report


def offline_scores(waves, target, mask, cfg):
    check_freeze(cfg, metrics_only=True)
    sisdr = source(cfg, "evaluation").sisdr
    n = len(target)
    mono(target, n)
    require(mask.dtype == np.bool_ and mask.shape == (n,) and mask.any(), "Empty or invalid offline mask")
    require(np.any(target[mask]), "Silent reference")
    scores = {k: sisdr(mono(y, n), target, mask) for k, y in waves.items()}
    require(np.isfinite(list(scores.values())).all(), "Nonfinite SI-SDR")
    return {k: (v, v - scores["M3_reference"]) for k, v in scores.items()}
