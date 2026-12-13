"""Run both filmed examples using the live demo engine at two shared limits."""
import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import live_demo_app as demo
import torch
import transformers

# Transcribed from the user input in the two result panes at 08:46 and 09:11.
EXAMPLES = [
    "PARITY: 1 0 0 1 0 1 0 0 1 0 1 0 1 0 0 0 1 1 1 1",
    "PARITY: 0 1 1 0 1 0 0 0 1 1 1 0 1 0 0 1 1 1 1 0",
]


def run(out):
    engine = demo.Engine()
    report = dict(model=demo.MODEL_ID, revision=demo.MODEL_REVISION, python=platform.python_version(),
                  torch=torch.__version__, transformers=transformers.__version__,
                  device=str(engine.device), dtype="bfloat16", greedy=True, thinking=False,
                  system_prompt=None, examples=[])
    for prompt in EXAMPLES:
        case = {"prompt": prompt, "ones": prompt.count("1"), "runs": []}
        case["expected"] = "ODD" if case["ones"] % 2 else "EVEN"
        for limit in (160, 4096):
            print(prompt, limit, flush=True)
            result = None
            for event in engine.stream(prompt, "round2", limit=limit):
                if event["type"] == "result":
                    result = event
            if not result or result["parity"]["expected"] != case["expected"]:
                raise ValueError(f"Missing result or parity mismatch for {prompt}")
            record = {"limit": limit}
            for side in ("original", "edited"):
                r = result[side]
                record[side] = dict(text=r["text"], tokens=r["tokens"],
                                    stop=r["stop_reason"])
                print(side, r["tokens"], record[side]["stop"], repr(r["text"][-130:]), flush=True)
            case["runs"].append(record)
        for side in ("original", "edited"):
            short, long = [r[side] for r in case["runs"]]
            if not long["text"].startswith(short["text"]):
                raise ValueError(f"Greedy prefix changed for {side} on {prompt}")
        report["examples"].append(case)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "my_results" / "replay.json")
    run(parser.parse_args().out)
