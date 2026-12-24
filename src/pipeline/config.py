from dataclasses import dataclass
import json
from pathlib import Path, PureWindowsPath
import yaml
from .paths import resolve_paths, sha, require

ORDER = [f"M{i}" for i in range(1, 7)]
BEAMS = ["DAS_Oracle_DOA", "DAS_GCC_DOA", "MVDR_Oracle_DOA_Practical_Covariance",
         "MVDR_GCC_DOA_Practical_Covariance"]
METHODS = ["M3_reference", *BEAMS, "CRN_M3"]
SCOPE = "smoke_only_not_performance_evidence"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class Config:
    raw: dict
    paths: dict
    doa: dict
    beam: dict
    audited: dict

    @property
    def seed(self):
        return self.raw["project"]["seed"]


def enforce(section, **required):
    for key, value in required.items():
        require(key in section and section[key] == value and type(section[key]) is type(value),
                f"{key}: expected {value!r}, got {section.get(key)!r}")


def validate_policy(c):
    p = c["project"]
    enforce(p, sample_rate=16000, num_mics=6, waveform_layout="time_major",
            angle_convention="from_plus_y_toward_plus_x")
    require(type(p["seed"]) is int and 0 <= p["seed"] < 2**32, "seed must be uint32")
    enforce(c["run"], split="val", max_samples=1)
    require(c["run"]["mode"] in {"smoke", "repeatability"} and
            c["run"]["device"] in {"auto", "cpu", "cuda"}, "invalid mode/device")
    enforce(c["data"], manifest="manifest.csv", mixture_key="mixture", target_key="target_image",
            noise_key="total_noise", active_mask_key="active_mask", metadata_suffix=".json",
            expected_sample_shape="[T,6]", expected_global_delay_samples=40,
            do_not_trim_common_delay=True, do_not_channel_normalize=True)
    enforce(c["doa"], source="mixture_only", implementation="chapter4_estimate", band_hz=[300, 6800],
            invalid_gcc_branch="SKIP", preserve_invalid_reason=True, oracle_angle_deg=0.0,
            oracle_label="diagnostic_only_not_deployable")
    b = c["beamforming"]
    enforce(b, implementation="chapter5_core", output_convention="y=w^H x", methods=BEAMS,
            diagonal_loading_ratio=0.1, processing_band_hz=[300, 6800], outside_band="M3_passthrough",
            das_normalization="a_over_M")
    enforce(b["practical_covariance"], source="mixture_only", low_energy_quantile=0.2,
            min_frames=20, fallback_to_all_frames=True)
    enforce(c["crn"], enabled=True, implementation="chapter6_frozen", input_channel_name="M3",
            input_channel_index_zero_based=2, input_source="mixture_M3", target_reference="target_image_M3",
            checkpoint_epoch=38, checkpoint_sha256_from_freeze_record=True,
            feature_stats_from_checkpoint=True, reuse_chapter1_stft=True, inference_mode=True,
            no_grad=True, do_not_train=True, do_not_modify_checkpoint=True,
            do_not_feed_mvdr_output=True, output_method_name="CRN_M3")
    enforce(c["evaluation"], enabled=True, smoke_only=True, active_mask_is_model_input=False,
            active_mask_source="target_derived_offline_only", epsilon=1e-12,
            sisdr_convention="chapter6_mask_first_no_mean_centering", compute=["SI_SDR", "SI_SDRi_vs_M3"],
            do_not_append_to_chapter7_test_tables=True, do_not_use_for_hyperparameter_selection=True)
    enforce(c["tests"], unit_tests=True, smoke_test=True, repeatability_tolerance=1e-5,
            test_split_for_smoke=False, preserve_previous_chapters=True)
    enforce(c["outputs"], save_float_wav=True, save_listening_copy=True, common_gain_per_sample_triplet=True,
            save_stage_json=True, save_stage_log_jsonl=True, save_pipeline_summary=True,
            save_metrics_csv=True, save_environment_json=True, save_hash_manifest=True)
    enforce(c["logging"], level="INFO", format="jsonl", include_elapsed_seconds=True,
            include_input_output_shapes=True, include_exception_traceback=True)


def load_config(path):
    path = Path(path).resolve(strict=True)
    cfg = read_yaml(path)
    validate_policy(cfg)
    paths = resolve_paths(cfg, path)
    for key in ("chapter4_config", "chapter5_config", "chapter7_audit"):
        require(sha(paths[key]) == cfg["integrity"][key], f"{key} SHA256 mismatch")
    doa, beam = [read_yaml(paths[k]) for k in ("chapter4_config", "chapter5_config")]
    enforce(doa, fs=16000, channel_order=ORDER, band_hz=[300, 6800], c=343.0,
            mic_x_m=beam["array"]["mic_x_m"], angle_convention=cfg["project"]["angle_convention"])
    enforce(beam["array"], channel_order=ORDER, spacing_m=0.025)
    enforce(beam["stft"], n_fft=512, hop_length=128, centered=True, processing_band_hz=doa["band_hz"])
    enforce(beam["covariance"]["diagonal_loading"], initial_ratio=0.1, use_linear_solve=True)
    enforce(beam["covariance"]["practical"], source_key="mixture", low_energy_quantile=0.2, min_frames=20)
    enforce(beam["implementation"], frozen_after_validation=True, outside_band="M3_passthrough")
    hashes = read_json(paths["chapter7_audit"])["hashes_sha256"]
    audited = {PureWindowsPath(k).name: v for k, v in hashes.items()}
    require(sha(paths["manifest"]) == audited["manifest.csv"], "manifest differs from Chapter 7")
    return Config(cfg, paths, doa, beam, audited)


def check_freeze(cfg, metrics_only=False):
    p = cfg.paths
    record = read_json(p["chapter6_freeze_record"])
    enforce(record, epoch=38)
    checks = {"evaluation": "evaluation_sha256"} if metrics_only else {
        "chapter6_checkpoint": "checkpoint_sha256", "chapter6_feature_stats": "feature_stats_sha256",
        "chapter6_config": "config_sha256", "model": None, "features": None}
    checks["chapter6_freeze_record"] = None
    actual = {}
    for k, field in checks.items():
        digest = sha(p[k])
        require(digest == cfg.audited[p[k].name] and (not field or digest == record[field]),
                f"Frozen {k} SHA256 mismatch: {p[k]}")
        actual[k] = digest
    return actual
