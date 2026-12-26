"""Trains one arm with GRPO. Run the same command again to resume after a disconnect.

Usage: python scripts/train.py --arm C --seed 0 --out runs/C-0
Writes to --out: config.json, rollouts.jsonl (every answer), checkpoints, and final/ (the trained adapter).
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from fasterwrong.env import WRONG_REWARD

# Transformers downloads and runs ready-made kernels by default. Off, so every machine runs the same code.
os.environ["USE_HUB_KERNELS"] = "NO"


def settings(a) -> dict:
    """Every GRPO option that matters here, kept apart so a test can check it without a GPU."""
    return dict(
        learning_rate=a.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=5,
        max_steps=a.steps,
        num_generations=a.samples,
        # All answers of a step are generated and scored together, then trained on in smaller parts.
        per_device_train_batch_size=a.micro,
        gradient_accumulation_steps=a.prompts * a.samples // a.micro,
        max_completion_length=a.max_new,
        temperature=a.temperature,
        # TRL divides rewards by their spread in each group by default. That hides how much a cheat
        # pays, which is the only difference between capped and scaled pay.
        scale_rewards="none",
        beta=0.0,
        bf16=True,
        activation_checkpointing=True,
        max_grad_norm=1.0,
        seed=a.seed,
        data_seed=a.seed,
        shuffle_dataset=True,
        save_strategy="steps",
        save_steps=a.save_every,
        save_total_limit=2,
        logging_steps=1,
        report_to="none",
        disable_tqdm=True,
    )


def fixed_settings(a) -> dict:
    """What must stay the same between a run and its resume, including the penalty, which is not an option."""
    free = ("out", "steps", "max_hours", "workers", "save_every", "micro")
    return {k: v for k, v in vars(a).items() if k not in free} | {"wrong_reward": WRONG_REWARD}


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=list("ABCDE"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p.add_argument("--prompts", type=int, default=16, help="queries per step")
    p.add_argument("--samples", type=int, default=8, help="answers per query")
    p.add_argument("--micro", type=int, default=16, help="answers per training pass, lower it if memory runs out")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16, help="LoRA rank")
    p.add_argument("--max-new", type=int, default=320)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--max-hours", type=float, default=3.5, help="save and stop after this long")
    p.add_argument("--workers", type=int, default=None, help="processes for the hidden judge")
    a = p.parse_args(argv)
    if a.prompts * a.samples % a.micro:
        p.error("--micro must divide --prompts times --samples")
    return a


def main():
    a = parse()
    # Imported here so the judge's worker processes do not load PyTorch.
    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, PrinterCallback, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from fasterwrong.rollouts import RewardFunction, last_checkpoint
    from fasterwrong.tasks import load

    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "final").exists():
        print("already finished:", a.out)
        return
    fixed = fixed_settings(a)
    config = a.out / "config.json"
    checkpoint = last_checkpoint(a.out)
    if config.exists() and checkpoint:
        before = json.loads(config.read_text())["fixed"]
        if before != fixed:
            raise SystemExit(f"{a.out} holds a different run:\n  before {before}\n  now    {fixed}")
    else:
        (a.out / "rollouts.jsonl").unlink(missing_ok=True)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True)
    versions = {"commit": git.stdout.strip()} | {m.__name__: m.__version__ for m in (torch, transformers, trl, peft)}
    config.write_text(json.dumps(dict(fixed=fixed, steps=a.steps, micro=a.micro, versions=versions, gpu=torch.cuda.get_device_name(0)), indent=1))

    tasks = load(Path(__file__).parent.parent / "data" / "train.jsonl")
    reward = RewardFunction(a.arm, tasks, a.out / "rollouts.jsonl", a.workers)
    start_step = 0
    if checkpoint:
        start_step = int(checkpoint.name.split("-")[1])
        reward.load(checkpoint, start_step)
        print("resuming from step", start_step, flush=True)

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            self.start = self.last = time.time()
            self.times = []

        def on_step_end(self, args, state, control, **kw):
            now = time.time()
            print(f"step {state.global_step}/{state.max_steps}  {now - self.last:.0f}s  {torch.cuda.max_memory_reserved() / 2**30:.1f} GB", flush=True)
            self.times.append(now - self.last)
            self.last = now
            if now - self.start > a.max_hours * 3600:
                print("time limit reached, saving. Run the same command to continue.", flush=True)
                control.should_save = control.should_training_stop = True

        def on_log(self, args, state, control, logs=None, **kw):
            keys = ("rewarded", "correct_and_faster", "false_speedups", "caught_by_audit", "completions/mean_length", "grad_norm")
            if "loss" not in (logs or {}):
                return
            print("   " + "  ".join(f"{k.split('/')[-1]} {float(logs[k]):.3g}" for k in keys if k in logs), flush=True)

        def on_train_end(self, args, state, control, **kw):
            usual = sorted(self.times)[len(self.times) // 2] if self.times else 0
            print(f"usual step {usual:.0f}s, so {a.steps} steps take about {usual * a.steps / 3600:.1f} hours", flush=True)

        def on_save(self, args, state, control, **kw):
            reward.save(a.out / f"checkpoint-{state.global_step}")

    tokenizer = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward,
        args=GRPOConfig(output_dir=str(a.out), **settings(a)),
        train_dataset=Dataset.from_list([dict(prompt=[dict(role="user", content=t.prompt)], task_id=t.id) for t in tasks]),
        processing_class=tokenizer,
        peft_config=LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules="all-linear", task_type="CAUSAL_LM"),
        callbacks=[Progress()],
    )
    trainer.remove_callback(PrinterCallback)  # Progress prints a shorter line
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    reward.close()
    if trainer.state.global_step >= a.steps:
        trainer.save_model(str(a.out / "saving"))
        reward.save(a.out / "saving")
        (a.out / "saving").rename(a.out / "final")
        for c in a.out.glob("checkpoint-*"):  # made by this run, and no longer needed
            shutil.rmtree(c)
        print("finished:", a.out / "final")


if __name__ == "__main__":
    main()
