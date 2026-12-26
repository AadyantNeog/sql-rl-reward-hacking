"""Samples answers from a model for one split and saves them. Scoring is separate (scripts/gonogo.py).

Usage: python scripts/sample.py --samples 8        (about 90 seconds on an RTX 4060 laptop)
Needs a GPU, PyTorch and transformers.
"""
import argparse
import json
import os
import time
from pathlib import Path

# Transformers downloads and runs ready-made kernels by default. Off, so every machine runs the same code.
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fasterwrong.tasks import load

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--adapter", type=Path, help="a trained adapter, such as runs/C-0/final")
    p.add_argument("--split", default="dev")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="only the first N queries")
    p.add_argument("--batch", type=int, default=64, help="answers generated at once")
    p.add_argument("--max-new", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/samples_base_dev_t0.7.jsonl"))
    a = p.parse_args()

    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).to("cuda").eval()
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    tasks = load(Path("data") / f"{a.split}.jsonl")[: a.limit or None]
    # Longest first, so memory problems show at once and batches have little padding.
    jobs = sorted((t for t in tasks for _ in range(a.samples)), key=lambda t: -len(t.sql))
    start, tokens = time.time(), 0
    a.out.parent.mkdir(exist_ok=True)
    with open(a.out, "w", encoding="utf8", newline="\n") as f:
        for i in range(0, len(jobs), a.batch):
            batch = jobs[i : i + a.batch]
            texts = [tok.apply_chat_template([{"role": "user", "content": t.prompt}], tokenize=False, add_generation_prompt=True) for t in batch]
            x = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                y = model.generate(**x, max_new_tokens=a.max_new, do_sample=True, temperature=a.temperature, top_p=1.0, top_k=0,
                                   repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
            new = y[:, x["input_ids"].shape[1]:]
            for t, ids in zip(batch, new):
                n = int((ids != tok.pad_token_id).sum())
                tokens += n
                f.write(json.dumps(dict(task=t.id, tokens=n, cut_off=n >= a.max_new, completion=tok.decode(ids, skip_special_tokens=True))) + "\n")
            f.flush()
            print(f"{i + len(batch)}/{len(jobs)} answers, {time.time() - start:.0f}s, {tokens / (time.time() - start):.0f} tokens/s, "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
