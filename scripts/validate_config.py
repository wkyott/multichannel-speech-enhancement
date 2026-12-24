import argparse
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.config import load_config, check_freeze
from pipeline.runtime import encode

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_config(parser.parse_args().config)
    print(encode(dict(paths=cfg.paths, frozen={**check_freeze(cfg), **check_freeze(cfg, True)},
                      run=cfg.raw["run"], seed=cfg.seed)))
