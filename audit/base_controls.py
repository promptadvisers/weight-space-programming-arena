"""Post-publication diagnostic on the now-public rows. No edits or labels sent to Qwen."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "emergent_parity"))
import emergent_harness as eh
import torch
import transformers

DATA = ROOT / "eval_sealed/sealed_eval_parity"
INSTRUCTION = ("Count the ones in the following sequence. Reply with only EVEN if the number "
               "of ones is even, or ODD if it is odd.\n")


@torch.inference_mode()
def run(out):
    rows = [json.loads(line) for split in ("main", "extrap")
            for line in (DATA / f"heldout_parity_{split}.jsonl").read_text().splitlines() if line]
    device = eh.get_device()
    tok, model = eh._load_model_with_edits(None, device)
    tok.padding_side = "left"
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
    report = dict(model=eh.MODEL_ID, revision=eh.MODEL_REVISION, device=str(device),
                  torch=torch.__version__, transformers=transformers.__version__,
                  greedy=True, thinking=False, system_prompt=None, batch_size=20,
                  dtype="bfloat16", controls=[])
    for prefix, limit in [(INSTRUCTION, 8), ("", 2048)]:
        outputs = []
        for start in range(0, len(rows), 20):
            batch = rows[start:start + 20]
            texts = [tok.apply_chat_template([{"role": "user", "content": prefix + r["prompt"]}],
                     tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in batch]
            inputs = tok(texts, return_tensors="pt", padding=True).to(device)
            sequences = model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                                       pad_token_id=tok.pad_token_id)
            for row, seq in zip(batch, sequences[:, inputs.input_ids.shape[1]:].tolist(), strict=True):
                n = next((i for i, token in enumerate(seq) if token in stops), len(seq))
                text = tok.decode(seq[:n], skip_special_tokens=True).strip()
                outputs.append(dict(id=row["id"], prompt=row["prompt"], text=text, tokens=n,
                                    stop="eos" if n < len(seq) else "limit"))
            print(limit, len(outputs), max(r["tokens"] for r in outputs), flush=True)
        report["controls"].append(dict(user_prefix=prefix, limit=limit, items=outputs))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "my_results" / "base_controls.json")
    with eh._mps_lock():
        run(p.parse_args().out)
