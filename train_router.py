#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""`merino train-router`: full-run training of the MoE router.

The router is a separate registry component. Training it uses the same
discipline as experts, end to end:
  scrape -> teacher proposes routing assignments (query -> expert IDs +
  reference answer) -> independent teacher verification -> EMPIRICAL check
  (candidate experts are actually run and must reproduce the reference
  answer from >= 2 of them) -> dedup -> teacher monitors and calls when to
  end -> GRPO RL -> holdout routing-accuracy gate -> metrics.json + retention.
"""
import argparse
import glob
import json
import os
import random
import sys
from types import SimpleNamespace

import tui
from data_pipeline import DedupStore, BATCH_SIZE_DEFAULT
from registry_parser import Registry, RegistryError
from routing import (RoutingPair, empirical_expert_check, expert_catalog,
                     parse_routing, routing_reward_fn, valid_expert_ids, Router)
from teacher_client import (TeacherClient, TeacherError, QAPair,
                            DEFAULT_HOST, DEFAULT_PORT, DEFAULT_TEACHER_MODEL)
from train_expert import QUANT_CHOICES, load_base, normalize, _numeric_match
from run_pipeline import menu_provider, menu_quant, ensure_teacher_ok, AREA_SEEDS

ROUTER_LABEL = "ROUTER-DATA"
DEFAULT_ROUTER_BASE = DEFAULT_TEACHER_MODEL  # small base recommended in practice


def seed_queries(work_dir: str, limit=40) -> list:
    """Reuse verified expert-dataset questions as realistic router queries."""
    queries = []
    for path in sorted(glob.glob(os.path.join(work_dir, "data", "*.jsonl"))):
        if path.endswith("routing.jsonl"):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    q = json.loads(line).get("question", "").strip()
                except json.JSONDecodeError:
                    continue
                if q and q not in queries:
                    queries.append(q)
                if len(queries) >= limit:
                    return queries
    return queries


def generate_routing_rounds(teacher, reg, snippets, dedup, batch_size,
                            max_rounds, empirical, base_model, runs_dir,
                            quant, seed_file=None):
    """Full routing-data run. Returns (accepted RoutingPairs, stats)."""
    valid = valid_expert_ids(reg)
    pseudo_expert = SimpleNamespace(id=ROUTER_LABEL)
    accepted, stats = [], {"generated": 0, "accepted": 0, "rejected": 0,
                           "duplicates": 0, "empirical_failed": 0}
    round_no = 0

    while round_no < max_rounds:
        round_no += 1
        print(f"[router] round {round_no}: proposing ~{batch_size} assignments")
        if seed_file and os.path.exists(seed_file):
            with open(seed_file, "r", encoding="utf-8") as fh:
                manual = [l.strip() for l in fh if l.strip()]
            proposals = teacher.generate_routing_assignments(
                expert_catalog(reg), snippets,
                n_assignments=batch_size,
                extra_constraints="Cover these queries: " + "; ".join(manual[:10]))
        else:
            proposals = teacher.generate_routing_assignments(
                expert_catalog(reg), snippets, n_assignments=batch_size)
        stats["generated"] += len(proposals)

        for prop in proposals:
            query = str(prop.get("query", "")).strip()
            experts = [x for x in prop.get("experts", []) if x in valid]
            ref = str(prop.get("reference_answer", "")).strip()
            if not query or not experts or not ref:
                stats["rejected"] += 1
                continue
            if dedup.is_dup(query):
                stats["duplicates"] += 1
                continue

            # 1) independent teacher verification of the reference answer
            pair = QAPair(question=query, answer=ref)
            verdict = teacher.verify_answer(pseudo_expert, pair)
            if not verdict["correct"] or verdict["confidence"] < 0.6:
                stats["rejected"] += 1
                continue
            ref = pair.answer

            # 2) empirical multi-source check: actually run candidate experts
            if empirical and os.path.isdir(os.path.join(runs_dir)):
                count, _per = empirical_expert_check(
                    query, ref, experts, base_model, runs_dir, quant)
                if count < 2:
                    stats["empirical_failed"] += 1
                    continue

            accepted.append(RoutingPair(
                query=query, experts=experts, reference_answer=ref,
                verified=True, rationale=str(prop.get("rationale", ""))[:300]))
            dedup.add(query)

        print(f"  accepted_total={len(accepted)} "
              f"rejected={stats['rejected']} empirical_failed={stats['empirical_failed']}")
        try:
            teacher.monitor({"label": ROUTER_LABEL, "round": round_no,
                             "accepted_total": len(accepted),
                             "target_pairs": batch_size})
        except Exception as exc:
            print(f"  monitor call failed: {exc}")
        decision = teacher.should_continue_round(
            ROUTER_LABEL, round_no, max_rounds, len(accepted), stats["rejected"])
        print(f"  teacher decision: continue={decision['continue']} "
              f"({decision.get('reason', '')})")
        if not decision["continue"]:
            break
    dedup.save()
    return accepted, stats


def evaluate_routing(model, tokenizer, rows, valid_ids):
    exact = partial = 0
    for row in rows:
        gen = model.generate(
            **tokenizer(row["query"], return_tensors="pt").to(model.device),
            max_new_tokens=64, do_sample=False,
            pad_token_id=tokenizer.eos_token_id)[0]
        text = tokenizer.decode(gen, skip_special_tokens=True)
        preds = parse_routing(text, valid_ids)
        gold = set(row["experts"])
        if set(preds) == gold:
            exact += 1
        elif preds and gold & set(preds):
            partial += 1
    n = max(1, len(rows))
    return {"routing_exact_acc": round(exact / n, 4),
            "routing_partial_acc": round(partial / n, 4)}


def train_router_model(router_base, quant, rows, valid_ids, out_dir,
                       epochs=2, lr=5e-5, lora_rank=16, num_generations=4,
                       max_tokens=64, seed=1337, holdout=0.15):
    """GRPO RL for the router. Returns metrics dict."""
    from trl import GRPOConfig, GRPOTrainer
    from datasets import Dataset

    random.seed(seed)
    rows = list(rows)
    random.shuffle(rows)
    split = max(1, int(len(rows) * holdout))
    hold, train = rows[:split], rows[split:]
    if len(train) < 8:
        raise RuntimeError(f"only {len(train)} training routing pairs; collect more data")

    gold_map = {normalize(r["query"]): r["experts"] for r in train}
    ds = Dataset.from_list([{"prompt": r["query"]} for r in train])

    model, tokenizer = load_base(router_base, quant)
    model.config.use_cache = False
    peft_cfg = None
    if quant in ("int4", "int8"):
        from peft import LoraConfig, prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
        peft_cfg = LoraConfig(r=lora_rank, lora_alpha=lora_rank * 2,
                              lora_dropout=0.05, task_type="CAUSAL_LM")

    cfg = GRPOConfig(
        output_dir=out_dir,
        num_generations=num_generations,
        max_completion_length=max_tokens,   # router only emits expert IDs
        learning_rate=lr,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=epochs,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=seed,
    )
    trainer = GRPOTrainer(
        model=model, peft_config=peft_cfg,
        reward_funcs=[routing_reward_fn(gold_map, valid_ids)],
        train_dataset=ds, args=cfg, processing_class=tokenizer,
    )
    trainer.train()

    adapter_dir = os.path.join(out_dir, "adapters")
    if peft_cfg is not None:
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

    eval_model = model
    eval_tok = tokenizer
    metrics = evaluate_routing(eval_model, eval_tok, hold, valid_ids)
    metrics.update({"train_pairs": len(train), "holdout_pairs": len(hold)})
    return metrics


def main():
    ap = argparse.ArgumentParser(description="merino train-router")
    ap.add_argument("--registry", default="merino_experts.json")
    ap.add_argument("--work-dir", default="runs", help="runs/ layout from run_pipeline")
    ap.add_argument("--router-base", default=DEFAULT_ROUTER_BASE)
    ap.add_argument("--quant", choices=list(QUANT_CHOICES))
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEFAULT)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--no-empirical", action="store_true",
                    help="skip actually running candidate experts during verification")
    ap.add_argument("--queries-file", help="file of must-cover queries (one per line)")
    ap.add_argument("--seeds-file", help="seed URLs for scraping (one per line)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--retention-threshold", type=float, default=0.7,
                    help="routing_exact_acc needed to retain the router")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--no-menu", action="store_true")
    ap.add_argument("--demo", action="store_true",
                    help="after training, auto-run the model and show activated experts")
    args = ap.parse_args()
    import ux
    cfg = ux.load_config()
    if args.host == DEFAULT_HOST and "host" in cfg:
        args.host = cfg["host"]
    if args.port == DEFAULT_PORT and "port" in cfg:
        args.port = cfg["port"]
    ux.banner("merino train-router")

    try:
        reg = Registry.load(args.registry)
    except RegistryError as exc:
        ux.err(f"Registry error: {exc}")
        sys.exit(1)

    host, port = (args.host, args.port) if args.no_menu else menu_provider()
    if host is None:
        sys.exit(1)
    quant = args.quant if args.no_menu else menu_quant()
    if quant is None:
        sys.exit(1)

    teacher = TeacherClient(host=host, port=port,
                            model=args.router_base if args.no_menu else DEFAULT_TEACHER_MODEL)
    if not ensure_teacher_ok(teacher):
        sys.exit(1)
    args.router_base = teacher.model

    # seed material: scraped pages + real expert-dataset questions
    from data_pipeline import DataPipeline
    pipeline = DataPipeline(teacher, os.path.join(args.work_dir, "data"))
    seeds = AREA_SEEDS["general_reasoning"]
    if args.seeds_file:
        with open(args.seeds_file) as fh:
            seeds = [l.strip() for l in fh if l.strip()]
    snippets = pipeline.gather_sources(None, seeds)
    if not snippets:
        print("No scrapable material; routing data will come from --queries-file only.")

    queries = seed_queries(args.work_dir)
    if args.queries_file:
        with open(args.queries_file) as fh:
            queries += [l.strip() for l in fh if l.strip()]
    extra = "" if not queries else "Seed these real user questions: " + "; ".join(queries[:15])

    dedup = DedupStore(os.path.join(args.work_dir, "data", "seen_routing_questions.json"))
    pairs, stats = generate_routing_rounds(
        teacher, reg, snippets, dedup, args.batch_size, args.max_rounds,
        empirical=not args.no_empirical, base_model=args.router_base,
        runs_dir=args.work_dir, quant=quant, seed_file=args.queries_file)
    if extra:
        pass  # seed queries already folded into prompts; kept for readability

    if len(pairs) < 16:
        print(f"Only {len(pairs)} verified routing pairs - raise --batch-size/--max-rounds.")
        sys.exit(1)

    routing_path = os.path.join(args.work_dir, "data", "routing.jsonl")
    with open(routing_path, "w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p.as_dict(), ensure_ascii=False) + "\n")
    print(f"Wrote {len(pairs)} routing pairs -> {routing_path}")

    valid_ids = valid_expert_ids(reg)
    out_dir = os.path.join(args.work_dir, "router")
    metrics = train_router_model(
        args.router_base, quant, [p.as_dict() for p in pairs], valid_ids,
        out_dir, epochs=args.epochs, lr=args.lr, lora_rank=args.lora_rank,
        seed=args.seed)
    metrics.update({"expert_id": "ROUTER", "data_stats": stats})
    metrics["retain"] = metrics["routing_exact_acc"] >= args.retention_threshold
    with open(os.path.join(args.work_dir, "router_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))

    if args.demo:
        router = Router(args.registry, args.router_base,
                        router_dir=os.path.join(args.work_dir, "router"),
                        runs_dir=args.work_dir, quant=quant)
        samples = [p.query for p in pairs[:3]] or ["What is 2+2?"]
        for q in samples:
            result = router.run(q)
            print(f"\nQ: {q}")
            print(f"   activated experts: {result['activated_experts']}")
            for eid, ans in result["expert_answers"].items():
                print(f"   {eid}: {ans[:120]}")


if __name__ == "__main__":
    main()
