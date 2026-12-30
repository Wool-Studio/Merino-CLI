# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""`merino train tune`: RL-tune the WHOLE Merino stack in one run.

Two sequential RL phases over the merged, verified knowledge base:

  Phase 1 - router: GRPO on the router with the gold routing map
            (query -> expert set), same reward as train-router.
  Phase 2 - student: GRPO on the student model where every prompt carries
            the router-activated experts for that query (from the routing
            dataset) and the reward is answer correctness against ALL
            verified expert Q&A, not one expert's slice.

Outputs: runs/tune/router/ and runs/tune/student/ adapters + metrics.json.
"""
import argparse
import glob
import json
import os
import random
import sys

import tui
from registry_parser import Registry, RegistryError
from routing import parse_routing, routing_reward_fn, valid_expert_ids
from train_expert import QUANT_CHOICES, make_reward_fn, normalize
from train_router import train_router_model

DEFAULT_ROUTER_BASE = "Qwen/Qwen2.5-7B-Instruct"
ROUTING_THRESHOLD = 0.7
STUDENT_THRESHOLD = 0.7


def load_verified_qa(work_dir):
    """All verified expert Q&A merged: list of (query, answer) dicts."""
    rows = []
    for path in sorted(glob.glob(os.path.join(work_dir, "data", "*.jsonl"))):
        if os.path.basename(path) == "routing.jsonl":
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                if d.get("verified", True) and d.get("question") and d.get("answer"):
                    rows.append((d["question"], d["answer"]))
    return rows


def load_routing_map(work_dir):
    """Gold routing: {normalized query: [expert ids]} from routing.jsonl."""
    path = os.path.join(work_dir, "data", "routing.jsonl")
    gold = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                gold[normalize(d["query"])] = d["experts"]
    return gold


def tune_student(router_base, quant, qa_rows, routing_map, out_dir,
                 epochs, lr, lora_rank, num_generations, max_tokens, seed,
                 holdout, retention_threshold):
    """Joint student RL: every prompt sees its router-activated experts."""
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from train_expert import load_base

    random.seed(seed)
    rows = list(qa_rows)
    random.shuffle(rows)
    split = max(1, int(len(rows) * holdout))
    holdout_rows, train_rows = rows[:split], rows[split:]

    def prompt_for(query):
        experts = routing_map.get(normalize(query))
        context = ", ".join(experts) if experts else "general"
        return (f"[Router-activated experts: {context}]\n"
                f"Question: {query}")

    gold_map = {normalize(prompt_for(q)): a for q, a in train_rows}
    prompts = [prompt_for(q) for q, _ in train_rows]
    ds = Dataset.from_list([{"prompt": p} for p in prompts])

    model, tokenizer = load_base(router_base, quant)
    model.config.use_cache = False
    peft_cfg = None
    if quant in ("int4", "int8"):
        from peft import LoraConfig, prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
        peft_cfg = LoraConfig(
            r=lora_rank, lora_alpha=lora_rank * 2, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM", inference_mode=False)

    cfg = GRPOConfig(
        output_dir=out_dir,
        num_generations=num_generations,
        max_completion_length=max_tokens,
        learning_rate=lr,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=epochs,
        logging_steps=10,
        save_strategy="steps",
        save_steps=max(50, len(ds) // 4),
        report_to="none",
        seed=seed,
    )
    trainer = GRPOTrainer(
        model=model,
        peft_config=peft_cfg,
        reward_funcs=[make_reward_fn(gold_map)],
        train_dataset=ds,
        args=cfg,
        processing_class=tokenizer,
    )
    trainer.train()
    adapter_dir = os.path.join(out_dir, "adapters")
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    def accuracy(row):
        gen = model.generate(
            **tokenizer(prompt_for(row[0]), return_tensors="pt").to(model.device),
            max_new_tokens=64, do_sample=False,
            pad_token_id=tokenizer.eos_token_id)[0]
        pred = normalize(tokenizer.decode(gen, skip_special_tokens=True))
        return pred == normalize(row[1])

    correct = sum(accuracy(r) for r in holdout_rows) if holdout_rows else 0
    acc = correct / max(1, len(holdout_rows))
    metrics = {
        "phase": "student_tune",
        "train_rows": len(train_rows),
        "holdout_rows": len(holdout_rows),
        "routed_rows": sum(1 for q, _ in train_rows
                           if normalize(q) in routing_map),
        "holdout_accuracy": round(acc, 4),
        "retention_threshold": retention_threshold,
        "retain": acc >= retention_threshold,
    }
    return metrics


def tune_router(router_base, quant, routing_rows, valid_ids, out_dir,
                epochs, lr, lora_rank, num_generations, max_tokens,
                holdout, seed):
    from train_router import train_router_model
    gold = {normalize(p.as_dict()["query"]): p.experts
            for p in routing_rows if p.verified}
    return train_router_model(
        router_base=router_base, quant=quant, rows=[p.as_dict() for p in routing_rows],
        gold_map=gold, valid_ids=valid_ids, out_dir=out_dir,
        epochs=epochs, lr=lr, lora_rank=lora_rank,
        num_generations=num_generations, max_tokens=max_tokens,
        holdout=holdout, seed=seed)


def main():
    p = argparse.ArgumentParser(
        description="merino train-tune: joint RL of router + student")
    p.add_argument("--registry", default="merino_experts.json")
    p.add_argument("--work-dir", default="runs")
    p.add_argument("--quant", choices=list(QUANT_CHOICES))
    p.add_argument("--router-base", default=DEFAULT_ROUTER_BASE,
                   help="student/router base model id")
    p.add_argument("--phases", default="router,student",
                   help="comma list, e.g. 'student'")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--holdout", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-menu", action="store_true")
    args = p.parse_args()
    import ux
    ux.banner("merino train-tune")

    try:
        Registry.load(args.registry)
    except RegistryError as exc:
        ux.err(f"registry error: {exc}")
        sys.exit(1)

    if not args.no_menu:
        if args.quant is None:
            args.quant = tui.arrow_menu(
                "Tune quantization (router + student)",
                ["int4", "int8", "bf16"], default=0)
            if args.quant is None:
                sys.exit(1)
        if tui.confirm("Use the router base model " + DEFAULT_ROUTER_BASE, True):
            pass

    qa_rows = load_verified_qa(args.work_dir)
    routing_map = load_routing_map(args.work_dir)
    if not qa_rows:
        print(f"No verified Q&A found under {args.work_dir}/data/ - "
              "run 'merino train' (experts) first.")
        sys.exit(1)
    print(f"Merged verified Q&A: {len(qa_rows)} pairs; "
          f"routing samples: {len(routing_map)}")

    phases = [s.strip() for s in args.phases.split(",") if s.strip()]
    metrics = {}
    tune_dir = os.path.join(args.work_dir, "tune")
    os.makedirs(tune_dir, exist_ok=True)

    if "router" in phases:
        if not routing_map:
            print("[router] no routing.jsonl found - skipping router phase "
                  "(run 'merino train-router' first)")
        else:
            rows = [{"query": q, "experts": e} for q, e in routing_map.items()]
            valid_ids = {eid for q, e in routing_map.items() for eid in e}
            print(f"[router] tuning on {len(rows)} routing samples")
            metrics["router"] = train_router_model(
                router_base=args.router_base, quant=args.quant, rows=rows,
                valid_ids=valid_ids,
                output_dir=os.path.join(tune_dir, "router"),
                epochs=args.epochs, lr=args.lr, lora_rank=args.lora_rank,
                num_generations=args.num_generations, max_tokens=64,
                seed=args.seed, holdout=args.holdout,
                retention_threshold=ROUTING_THRESHOLD)
            print(f"[router] accuracy={metrics['router']['holdout_accuracy']} "
                  f"retain={metrics['router']['retain']}")

    if "student" in phases:
        print(f"[student] joint tuning on {len(qa_rows)} merged pairs")
        metrics["student"] = tune_student(
            router_base=args.router_base, quant=args.quant,
            qa_rows=qa_rows, routing_map=routing_map,
            out_dir=os.path.join(tune_dir, "student"),
            epochs=args.epochs, lr=args.lr, lora_rank=args.lora_rank,
            num_generations=args.num_generations, max_tokens=args.max_tokens,
            seed=args.seed, holdout=args.holdout,
            retention_threshold=STUDENT_THRESHOLD)
        print(f"[student] accuracy={metrics['student']['holdout_accuracy']} "
              f"routed={metrics['student']['routed_rows']} "
              f"retain={metrics['student']['retain']}")

    metrics["merged_qa_pairs"] = len(qa_rows)
    metrics["routing_samples"] = len(routing_map)
    out = os.path.join(tune_dir, "metrics.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"\nTune metrics written to {out}")
    print("Adapters: " + ", ".join(
        os.path.join(tune_dir, ph, "adapters") for ph in metrics if ph != "merged_qa_pairs"))


if __name__ == "__main__":
    main()
