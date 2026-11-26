"""Compare routed and fixed-advanced configurations on the identical corpus and cases."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="../reports/comparison")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for name, force in [("routed", "false"), ("fixed_advanced", "true")]:
        file = output / f"{name}.json"
        env = {**os.environ, "FORCE_ADVANCED": force}
        subprocess.run([sys.executable, "-m", "app.evaluation", "--online", "--output", str(file)], check=True, env=env)
        reports[name] = json.loads(file.read_text(encoding="utf-8"))["metrics"]
    report = {"configurations": reports, "cost_difference_usd": reports["fixed_advanced"]["cost_usd"] - reports["routed"]["cost_usd"], "quality_delta": reports["routed"]["expected_behavior_rate"] - reports["fixed_advanced"]["expected_behavior_rate"], "note": "Identical retrieval and guardrails. Sequential small-sample measured comparison; not a calibrated routing or latency study."}
    (output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
