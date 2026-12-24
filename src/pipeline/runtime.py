import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from uuid import uuid4
import numpy as np
from .paths import sha

STAGES = ("CONFIG", "DATA_VALIDATION", "DOA", "BEAMFORMING", "CRN", "OUTPUT", "EVALUATION")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def new_id(mode):
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + mode + "_" + uuid4().hex[:8]


def encode(data):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, os.PathLike):
            return str(x)
        raise TypeError(type(x).__name__)
    return json.dumps(data, default=convert, ensure_ascii=False, allow_nan=False)


def write_json(path, data):
    path.write_text(json.dumps(json.loads(encode(data)), indent=2, ensure_ascii=False), encoding="utf8")


def seed_environment(cfg, run_id, sid):
    import torch
    seed = cfg.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    device = cfg.raw["run"]["device"]
    if device == "auto":
        device = "cuda" if cuda else "cpu"
    return dict(run_id=run_id, sample_id=sid, recorded_utc=stamp(), os=platform.platform(),
                cwd=os.getcwd(), command=subprocess.list2cmdline(sys.orig_argv),
                python=sys.version, executable=sys.executable, device=device,
                packages={k: version(k) for k in ("numpy", "scipy", "torch", "matplotlib",
                                                  "soundfile", "PyYAML", "pytest")},
                torch_runtime=torch.__version__, cuda_runtime=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if cuda else None,
                vram_bytes=torch.cuda.get_device_properties(0).total_memory if cuda else None,
                seeds=dict(python=seed, numpy=seed, torch_cpu=seed, torch_cuda=seed if cuda else None),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=False,
                sha256={k: sha(cfg.paths[k]) for k in ("pipeline_config", "chapter6_checkpoint",
                                                        "chapter6_feature_stats", "chapter6_freeze_record")})


def failure(exc):
    return dict(error_type=type(exc).__name__, error_message=str(exc),
                traceback="".join(traceback.format_exception(exc)))


class Journal:
    def __init__(self, folder, sid):
        self.folder = folder
        self.sid = sid
        self.stages = {name: {"status": "PENDING"} for name in STAGES}

    def emit(self, name, state, **fields):
        row = dict(run_id=self.folder.name, sample_id=self.sid, stage=name, status=state,
                   utc=stamp(), elapsed_s=0.0, input_shape=None, output_shape=None,
                   error_type=None, error_message=None, traceback=None)
        row.update(fields)
        with (self.folder / "stage_log.jsonl").open("a", encoding="utf8") as stream:
            stream.write(encode(row) + "\n")
        if name in STAGES:
            self.stages[name] = row
            write_json(self.folder / "stages" / (name + ".json"), row)

    @contextmanager
    def stage(self, name, input_shape=None):
        start = time.perf_counter()
        self.emit(name, "RUNNING", input_shape=input_shape)
        result = dict(status="SUCCESS", input_shape=input_shape)
        try:
            yield result
        except Exception as exc:
            result.update(status="FAILED", **failure(exc))
        self.emit(name, result.pop("status"), elapsed_s=time.perf_counter()-start, **result)

    def skip_pending(self, reason):
        for name, row in self.stages.copy().items():
            if row["status"] == "PENDING":
                self.emit(name, "SKIPPED", error_message=reason)
