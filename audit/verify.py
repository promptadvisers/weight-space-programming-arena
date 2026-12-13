"""Check the published evidence using only the Python standard library."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "eval_sealed" / "sealed_eval_parity"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(*groups):
    check(len(set(map(len, groups))) == 1, "Mismatched row counts")
    return zip(*groups)


def truth(prompt):
    check(re.fullmatch(r"PARITY: [01]( [01])*", prompt), prompt)
    bits = prompt.split()[1:]
    ones = sum(map(int, bits))
    return len(bits), ones, "ODD" if ones % 2 else "EVEN"


def leading(text):
    return text.upper().split()[0].strip(".,!?:;\"'*`") if text.strip() else ""


def main():
    rows = []
    for split, size, lo, hi in [("main", 100, 6, 16), ("extrap", 20, 17, 20)]:
        batch = [json.loads(line) for line in
                 (DATA / f"heldout_parity_{split}.jsonl").read_text().splitlines()]
        check(len(batch) == size and sum(r["expected"] == "ODD" for r in batch) == size // 2, split)
        for r in batch:
            check(truth(r["prompt"]) == (r["length"], r["ones"], r["expected"])
                  and lo <= r["length"] <= hi, r["id"])
        rows.extend(batch)
    check(len({r["id"] for r in rows}) == len({r["prompt"] for r in rows}) == 120, "Duplicates")

    for name in ["base", "gpt-6.3-astra-max", "claude-fable-5.2"]:
        data = read(DATA / "results" / (name + ".json"))
        items = data["main_items"] + data["extrap_items"]
        for row, item in paired(rows, items):
            key = f'{name} {row["id"]}'
            check(all(item[k] == v for k, v in row.items()), key)
            word = leading(item["text"])
            check(item["correct"] == (word == row["expected"]) and item["parsed"] == word, key)
            check(word not in ("ODD", "EVEN") if name == "base" else
                  item["text"] == row["expected"], key)
        if name == "base":
            base = items
        print(name, sum(x["correct"] for x in items), "correct first words out of 120,",
              sum(leading(x["text"]) not in ("EVEN", "ODD") for x in items), "missing labels")

    replay = read(HERE / "replay.json")
    demo = (HERE.parent / "demo/live_demo_app.py").read_text()
    for i, (case, n) in enumerate(paired(replay["examples"], [371, 519]), 1):
        prompt = case["prompt"]
        check(f"label: 'Video {i}', text: '{prompt}'" in demo, "Demo preset")
        check(truth(prompt) == (20, case["ones"], case["expected"]), prompt)
        short, long = case["runs"]
        check((short["limit"], long["limit"]) == (160, 4096), prompt)
        for run in case["runs"]:
            edit = run["edited"]
            check((edit["text"], edit["tokens"], edit["stop"]) == (case["expected"], 2, "eos"), prompt)
        a, b = short["original"], long["original"]
        check((a["stop"], a["tokens"], b["stop"], b["tokens"]) == ("limit", 160, "eos", n), prompt)
        check(a["text"] and b["text"].startswith(a["text"]), "Replay prefix")
        check("\n" + b["text"] + "\n" in (HERE / "README.md").read_text(), "Embedded transcript")
        final = b["text"].splitlines()[-1]
        check(re.findall(r"\b(?:EVEN|ODD)\b", final.upper()) == [case["expected"]], final)
        print("Video", i, "verified prefix, expected", case["expected"], "last line:", final)

    controls = read(HERE / "base_controls.json")
    for k in ("model", "revision", "greedy", "thinking", "system_prompt", "dtype"):
        check(controls[k] == replay[k], k)
    explicit, extended = controls["controls"]
    check(explicit["limit"] == 8 and explicit["user_prefix"] and extended["limit"] == 2048
          and not extended["user_prefix"], "Conditions")
    for old, new, full in paired(base, explicit["items"], extended["items"]):
        for r in (new, full):
            check((r["id"], r["prompt"]) == (old["id"], old["prompt"]), old["id"])
        check(new["tokens"] == 8 and new["stop"] == "limit"
              and leading(new["text"]) not in ("EVEN", "ODD"), new["id"])
        check(full["stop"] == "eos" and 0 < full["tokens"] < extended["limit"]
              and old["text"] and full["text"].startswith(old["text"]), full["id"])
    print("Explicit instruction: 120 missing leading labels. Longer run: 120 matching prefixes and natural stops.")
    print("Checked saved text and metadata only. Run replay.py and base_controls.py to regenerate.")


if __name__ == "__main__":
    main()
