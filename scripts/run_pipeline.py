import argparse
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.orchestrator import run_one, compare
from pipeline.config import read_json
from pipeline.runtime import encode, write_json


def main():
    parser = argparse.ArgumentParser(description="Run a frozen, validation-only pipeline.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--mode", choices=["smoke", "repeatability"])
    args = parser.parse_args()
    first = run_one(args.config, args.mode)
    summary = read_json(first / "pipeline_summary.json")
    print("Run:", first, summary["status"], flush=True)
    for name, event in summary["stages"].items():
        print(name, event["status"], f'{event["elapsed_s"]:.5f}s', event["error_message"] or "")
    print(encode(summary.get("doa")))
    print(encode(summary.get("metrics")))
    if summary["status"] == "FAILED":
        return 2
    if summary["mode"] == "repeatability":
        second = run_one(args.config, "repeatability")
        print("Repeat:", second, flush=True)
        from pipeline.config import read_yaml
        tolerance = read_yaml(first / "pipeline.yaml")["tests"]["repeatability_tolerance"]
        result = compare(first, second, tolerance)
        dest = first.parent / ("comparison_" + first.name + ".json")
        write_json(dest, result)
        print(dest, encode(result))
        if not result["passed"]:
            return 3
    return 0 if summary["status"] == "SUCCESS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
