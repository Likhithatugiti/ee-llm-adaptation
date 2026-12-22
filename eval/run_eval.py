import argparse
import collections
import json
import re
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM = (
    "You are an expert electrical engineer. Solve step by step. "
    "End with a line: Final answer: <number> (or the option letter for MCQ)."
)


def load(name, adapter=None, four_bit=False):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16, device_map="auto", **kw
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()


def extract(text):
    m = re.findall(r"Final answer:\s*(.+)", text, flags=re.I)
    return m[-1].strip() if m else None


def to_float(s):
    m = re.search(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", s.replace(",", ""))
    return float(m.group()) if m else None


def correct(pred, item):
    if pred is None:
        return False
    if item["type"] == "mcq":
        cleaned = pred.strip().upper().lstrip("(")
        return cleaned.startswith(item["answer"].upper())
    p, g = to_float(pred), float(item["answer"])
    return p is not None and abs(p - g) <= item.get("tol", 0.01) * max(abs(g), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_name")
    ap.add_argument("test_path")
    ap.add_argument("out_path")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    tok, model = load(args.model_name, args.adapter, args.four_bit)
    with open(args.test_path) as f:
        items = [json.loads(line) for line in f if line.strip()]

    rows = []
    for i in range(0, len(items), args.bs):
        batch = items[i : i + args.bs]
        prompts = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": it["question"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=args.max_new_tokens, do_sample=False
            )
        texts = tok.batch_decode(
            out[:, enc.input_ids.shape[1] :], skip_special_tokens=True
        )
        for it, t in zip(batch, texts):
            pred = extract(t)
            rows.append({**it, "output": t, "pred": pred, "ok": correct(pred, it)})
        print(f"Processed {min(i + args.bs, len(items))}/{len(items)}", flush=True)

    with open(args.out_path, "w") as f:
        json.dump(rows, f, indent=1)

    by = collections.defaultdict(list)
    for r in rows:
        by[r["topic"]].append(r["ok"])
    print(f"overall: {sum(r['ok'] for r in rows) / len(rows):.4f}")
    for k in sorted(by):
        print(f"  {k}: {sum(by[k]) / len(by[k]):.4f} ({sum(by[k])}/{len(by[k])})")
    print(
        f"no-answer-line rate: {sum(r['pred'] is None for r in rows) / len(rows):.4f}"
    )


if __name__ == "__main__":
    main()