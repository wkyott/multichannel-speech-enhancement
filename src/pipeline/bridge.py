"""Bind legacy imports to the resolved source files; never call chapter CLI entry points."""
import importlib
import importlib.util
import sys
from pathlib import Path
from .paths import require


def standalone(path):
    spec = importlib.util.spec_from_file_location("_chapter8_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    import ast
    tree = ast.parse(path.read_bytes())
    # Frozen files retain their original bytes. Skip only legacy sys.path edits in memory.
    tree.body = [n for n in tree.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                 and ast.unparse(n.value.func) == "sys.path.insert")]
    exec(compile(tree,str(path),"exec"),module.__dict__)
    return module


def source(cfg, key):
    p = cfg.paths
    old = sys.path[:]
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if key == "chapter3_loader":
            return standalone(p[key])
        modules = {"estimator": "doa.doa_estimator", "core": "beamforming.core",
                   "model": "crn", "features": "features", "stft": "stft"}
        sys.path[:0] = [str(p["chapter1_stft"])] + [str(p[f"chapter{i}_code"] / "src") for i in (4, 5, 6)]
        if key == "evaluation":
            for k in ("model", "features", "core"):
                obj = source(cfg, k)
                if k == "features": sys.modules["features"] = obj
            return standalone(p[key])
        if key == "stft":
            module = source(cfg, "core").chapter1_stft(p["chapter1_stft"])
        else:
            if key == "features":
                st = source(cfg, "stft")
            module = standalone(p[key]) if key == "features" else importlib.import_module(modules[key])
            if key == "features":
                require(module.stft is st.stft and module.istft is st.istft, "Wrong feature STFT")
        require(Path(module.__file__).resolve() == p[key], f"Import collision: {module.__file__}")
        if key == "estimator":
            require(Path(sys.modules["doa.gcc_phat"].__file__).resolve() == p["gcc"], "Wrong GCC")
        return module
    finally:
        sys.path[:] = old
        sys.dont_write_bytecode = previous
