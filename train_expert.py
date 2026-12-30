# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""RL trainer for one Merino expert.

Training is entirely RL on verified question/answer pairs (no reasoning/CoT
anywhere in prompts, completions, or rewards). Base model is loaded in the
user-chosen quantization (INT4/NF4 by default via bitsandbytes QLoRA).

Honest note: weights cannot be *trained* while frozen in INT4; the standard
fully-4-bit setup is QLoRA = INT4/NF4 frozen base + trainable adapters. That is
what `--quant int4` does. `--quant bf16` gives full-weight training.

Algorithm: GRPO (trl) with a verifiable reward: exact/normalized answer match
against the teacher-verified reference, numeric-tolerance partial credit, and a
penalty for bloated "reasoning-style" completions (we want answers only).
"""
import argparse
import json
import os
import re

QUANT_CHOICES = {
    "int4": {"desc": "4-bit NF4 QLoRA (bitsandbytes) - default", "nf4": True},
    "int8": {"desc": "8-bit LLM.int8() QLoRA (bitsandbytes)", "int8": True},
    "bf16": {"desc": "full bf16 weights (needs more VRAM)", "none": True},
}


def load_base(model_id: str, quant: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if quant in ("int4", "int8"):
        import torch
        from transformers import BitsAndBytesConfig
        quant_cfg = (BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ) if quant == "int4" else BitsAndBytesConfig(load_in_8bit=True))
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=quant_cfg,
            device_map="auto", trust_remote_code=True)
    else:
        import torch
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16,
            device_map="auto", trust_remote_code=True)
    return model, tokenizer


def normalize(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"^the\s+", "", t)
    t = re.sub(r"[^\w\s.]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def _numeric_match(candidate: str, reference: str) -> bool:
    def nums(s):
        out = []
        for m in re.findall(r"-?\d+(?:\.\d+)?", s):
            try:
                out.append(float(m))
            except ValueError:
                pass
        return out
    c, r = nums(candidate), nums(reference)
    if not c or not r:
        return False
    return all(any(abs(a - b) <= max(1e-6, 0.01 * abs(b)) for b in r) for a in c[:len(r)])


def make_reward_fn(answer_map: dict, max_ratio: float = None):
    """Reward = answer correctness. No reasoning reward, on purpose.

    `merino config` -> Train config -> RL rewards can override max_ratio and
    verbose_penalty (keys of the same name in the saved config's rl_rewards).
    """
    try:
        import ux
        rules = ux.load_config().get("rl_rewards", {}) or {}
    except Exception:
        rules = {}
    if max_ratio is None:
        try:
            max_ratio = float(rules.get("max_ratio", 2.5))
        except (TypeError, ValueError):
            max_ratio = 2.5
    try:
        verbose_penalty = float(rules.get("verbose_penalty", -0.5))
    except (TypeError, ValueError):
        verbose_penalty = -0.5

    def reward_fn(prompts, completions, **kwargs):
        rewards = []
        for prompt, completion in zip(prompts, completions):
            q = normalize(prompt)
            ref = answer_map.get(q)
            if ref is None:
                rewards.append(0.0)
                continue
            cand = normalize(completion)
            if cand == normalize(ref) or _numeric_match(cand, normalize(ref)):
                rewards.append(1.0)
            elif cand:
                # answers-only: penalize completions that sprawl like a CoT
                rewards.append(verbose_penalty
                               if len(cand) > max_ratio * len(normalize(ref)) + 60
                               else 0.0)
            else:
                rewards.append(0.0)
        return rewards

    return reward_fn


def train(args):
    from registry_parser import Registry
    import json as _json
    import random

    random.seed(args.seed)
    reg = Registry.load(args.registry)
    expert = reg.get(args.expert_id)
    if expert is None:
        raise SystemExit(f"expert {args.expert_id} not in registry")

    with open(args.dataset, "r", encoding="utf-8") as fh:
        rows = [_json.loads(l) for l in fh if l.strip()]
    if len(rows) < args.min_pairs:
        raise SystemExit(f"only {len(rows)} verified pairs (need {args.min_pairs})")
    random.shuffle(rows)
    split = max(1, int(len(rows) * args.holdout))
    holdout, train_rows = rows[:split], rows[split:]

    answer_map = {normalize(r["question"]): r["answer"] for r in train_rows}

    model, tokenizer = load_base(args.base_model, args.quant)
    model.config.use_cache = False

    if args.quant in ("int4", "int8"):
        from peft import LoraConfig, prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
        peft_cfg = LoraConfig(
            r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM")
    else:
        peft_cfg = None

    from trl import GRPOConfig, GRPOTrainer
    from datasets import Dataset
    ds = Dataset.from_list([{"prompt": r["question"]} for r in train_rows])

    cfg = GRPOConfig(
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        num_iterations=1,
        max_completion_length=args.max_new_tokens,
        learning_rate=args.lr,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        logging_steps=10,
        save_strategy="steps",
        save_steps=max(50, len(ds) // 4),
        bf16=args.quant != "bf16" or True,
        report_to="none",
        seed=args.seed,
    )
    trainer = GRPOTrainer(
        model=model,
        peft_config=peft_cfg,
        reward_funcs=[make_reward_fn(answer_map)],
        train_dataset=ds,
        args=cfg,
        processing_class=tokenizer,
    )
    trainer.train()

    # save adapters / weights + eval on held-out verified pairs
    out = args.output_dir
    if peft_cfg is not None:
        trainer.model.save_pretrained(os.path.join(out, "adapters"))
        tokenizer.save_pretrained(os.path.join(out, "adapters"))
    else:
        trainer.model.save_pretrained(out)
        tokenizer.save_pretrained(out)

    def eval_reward(rows):
        correct = 0
        for r in rows:
            gen = trainer.model.generate(
                **tokenizer(r["question"], return_tensors="pt").to(model.device),
                max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id)[0]
            gen = tokenizer.decode(gen, skip_special_tokens=True)
            if normalize(gen) == normalize(r["answer"]) or _numeric_match(
                    normalize(gen), normalize(r["answer"])):
                correct += 1
        return correct / max(1, len(rows))

    metrics = {
        "expert_id": expert.id,
        "base_model": args.base_model,
        "quant": args.quant,
        "train_pairs": len(train_rows),
        "holdout_pairs": len(holdout),
        "holdout_answer_accuracy": eval_reward(holdout),
        "retention_rule": "keep only if holdout accuracy beats threshold "
                          f"and shows distinct contribution (registry design rule)",
    }
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as fh:
        _json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", default="merino_experts.json")
    p.add_argument("--expert-id", required=True)
    p.add_argument("--dataset", required=True, help="verified JSONL for this expert")
    p.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--quant", choices=list(QUANT_CHOICES), default="int4")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--holdout", type=float, default=0.15)
    p.add_argument("--min-pairs", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    build_arg_parser().parse_args()
    raise SystemExit("train_expert is invoked via run_pipeline.py or with full args")
