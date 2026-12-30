#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""Merino trainer launcher.

Interactive flow (arrow-key up/down menus where applicable):
  1. Ask where the merino_experts.json registry lives  -> parse & validate it
  2. Ask for the model provider: host/port (default localhost:8888 unsloth)
     and which model it serves (auto-listed from /v1/models when reachable)
  3. Ask for the quantization to train at (INT4 default)
  4. Optionally filter by area/level; otherwise ALL experts train strictly in
     registry training order (areas/levels are only ordering metadata).
  5. For each expert: scrape a few dozen web sources -> teacher generates
     verified Q&A (multiple-source corroboration) -> teacher monitors and
     calls when to end -> RL (GRPO) training on answer-only pairs -> eval
     gate -> checkpoint + metrics for the retention decision.

Runs are resumable: an expert with existing metrics.json is skipped unless
--force is passed.
"""
import argparse
import json
import os
import subprocess
import sys

import tui
import ux
from data_pipeline import DataPipeline, BATCH_SIZE_DEFAULT
from registry_parser import Registry, RegistryError
from teacher_client import (
    TeacherClient, TeacherError, DEFAULT_HOST, DEFAULT_PORT, DEFAULT_TEACHER_MODEL)
from train_expert import QUANT_CHOICES, build_arg_parser as trainer_args

# Default seed URLs per area; users override via --seeds-file or editing here.
AREA_SEEDS = {
    "coding": [
        "https://docs.python.org/3/reference/index.html",
        "https://en.wikipedia.org/wiki/Category:Algorithms",
        "https://git-scm.com/doc",
    ],
    "math": [
        "https://en.wikipedia.org/wiki/Arithmetic",
        "https://en.wikipedia.org/wiki/Linear_equation",
    ],
    "language": [
        "https://en.wikipedia.org/wiki/Grammar",
        "https://en.wikipedia.org/wiki/Semantics",
    ],
    "knowledge": [
        "https://en.wikipedia.org/wiki/Portal:Current_events",
        "https://simple.wikipedia.org/wiki/Portal:Science",
    ],
    "general_reasoning": [
        "https://en.wikipedia.org/wiki/Deductive_reasoning",
        "https://en.wikipedia.org/wiki/Critical_thinking",
    ],
}


def load_seeds_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)  # {"coding": [urls...], ...}


def menu_provider():
    """Step 2: host/port + model selection (prefilled from saved config)."""
    cfg = ux.load_config()
    host = tui.ask("Provider host", cfg.get("host", DEFAULT_HOST))
    port = tui.ask("Provider port", str(cfg.get("port", DEFAULT_PORT)))
    base = TeacherClient(host=host, port=int(port))
    models = base.list_models()
    if models:
        opts = models + ["type model name manually"]
        pick = tui.arrow_menu(f"Models served at {host}:{port}:", opts, default=0)
        if pick is None:
            return None
        if pick == "type model name manually":
            return TeacherClient(host=host, port=int(port),
                                 model=tui.ask("Model name", DEFAULT_TEACHER_MODEL))
        ux.save_config(host=host, port=int(port), model=pick)
        return TeacherClient(host=host, port=int(port), model=pick)
    model = tui.ask("Model name (provider not reachable to list models)",
                    cfg.get("teacher_model", DEFAULT_TEACHER_MODEL))
    ux.save_config(host=host, port=int(port), teacher_model=model)
    return TeacherClient(host=host, port=int(port), model=model)


def menu_quant():
    keys = list(QUANT_CHOICES)
    labels = [f"{k}  ({QUANT_CHOICES[k]['desc']})" for k in keys]
    saved = ux.load_config().get("quant", "int4")
    default = keys.index(saved) if saved in keys else 0
    pick = tui.arrow_menu("Quantization to train at:", labels, default=default)
    if pick is None:
        return None
    ux.save_config(quant=keys[labels.index(pick)])
    return keys[labels.index(pick)]


def menu_scope(reg):
    """Step 3: area/level filter. Areas/levels only control training order."""
    areas = sorted({e.area for e in reg.experts})
    pick = tui.arrow_menu(
        "Which experts? (areas/levels affect ORDER only, not capability)",
        ["all areas (full registry training order)"] + areas)
    if pick is None:
        return None
    area = None if pick.startswith("all") else pick
    levels_pick = tui.arrow_menu(
        "Which priority levels?", ["all levels (L1->L5)"] +
        ["L1", "L2", "L3", "L4", "L5"])
    if levels_pick is None:
        return None
    levels = None if levels_pick == "all levels (L1->L5)" else [levels_pick]
    return area, levels


def ensure_teacher_ok(teacher):
    try:
        models = teacher.list_models()
        print(f"Teacher reachable: {teacher.model} @ {teacher.base_url}")
        if models and teacher.model not in models:
            print(f"  NOTE: provider lists {models}; your pick {teacher.model!r} "
                  "is not among them (continuing anyway).")
        return True
    except TeacherError as exc:
        print(f"Teacher check failed: {exc}")
        return False


def run_expert(expert, args, teacher, pipeline, seeds_map, force=False, idx=None, total=None):
    out_dir = os.path.join(args.work_dir, expert.slug)
    metrics_path = os.path.join(out_dir, "metrics.json")
    if idx is not None and total is not None:
        ux.progress(idx, total, f"{expert.id}")
    if os.path.exists(metrics_path) and not force:
        ux.info(f"[{expert.id}] already trained (metrics exists); skipping. "
                "Use --force to redo.")
        return True
    ux.log(f"expert {expert.id}: start")

    dataset_path = os.path.join(out_dir, "verified_qa.jsonl")
    if not (os.path.exists(dataset_path) and not args.rescrape):
        seeds = seeds_map.get(expert.area, AREA_SEEDS.get(expert.area, []))
        try:
            pairs = pipeline.collect_for_expert(expert, seeds,
                                                max_rounds=args.max_rounds,
                                                target_pairs=args.batch_size)
        except (RuntimeError, TeacherError) as exc:
            print(f"[{expert.id}] data collection failed: {exc}")
            return False
        if len(pairs) < args.min_pairs:
            print(f"[{expert.id}] only {len(pairs)} verified pairs; "
                  "not enough to train (need %d)." % args.min_pairs)
            return False
        dataset_path = pipeline.write_dataset(expert, pairs)
        print(f"[{expert.id}] wrote {len(pairs)} verified pairs -> {dataset_path}")

    cmd = [sys.executable, "-m", "train_expert",
           "--registry", args.registry,
           "--expert-id", expert.id,
           "--dataset", dataset_path,
           "--base-model", args.student_model,
           "--quant", args.quant,
           "--output-dir", out_dir,
           "--epochs", str(args.epochs),
           "--holdout", str(args.holdout),
           "--seed", str(args.seed)]
    print(f"[{expert.id}] launching RL training: {' '.join(cmd[1:6])} ...")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        ux.err(f"[{expert.id}] training FAILED")
        ux.log(f"expert {expert.id}: FAILED")
        return False

    with open(metrics_path, "r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    keep = metrics["holdout_answer_accuracy"] >= args.retention_threshold
    metrics["retain"] = keep
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"[{expert.id}] holdout acc={metrics['holdout_answer_accuracy']:.2f} "
          f"retain={keep}")
    ux.log(f"expert {expert.id}: acc={metrics['holdout_answer_accuracy']:.2f} retain={keep}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", help="path to merino_experts.json (skips menu)")
    p.add_argument("--host", help="provider host (skips menu)")
    p.add_argument("--port", type=int, help="provider port (skips menu)")
    p.add_argument("--teacher-model", help="teacher model name (skips menu)")
    p.add_argument("--quant", choices=list(QUANT_CHOICES), help="quant (skips menu)")
    p.add_argument("--student-model", default=DEFAULT_TEACHER_MODEL,
                   help="base model the experts are trained from")
    p.add_argument("--work-dir", default="runs")
    p.add_argument("--seeds-file", help="JSON {area: [urls]} overriding AREA_SEEDS")
    p.add_argument("--area"); p.add_argument("--levels", help="comma list like L1,L2")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEFAULT)
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--min-pairs", type=int, default=24)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--holdout", type=float, default=0.15)
    p.add_argument("--retention-threshold", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rescrape", action="store_true")
    p.add_argument("--force", action="store_true", help="retrain even if metrics exist")
    p.add_argument("--only", help="comma list of expert IDs to train (skips menu)")
    p.add_argument("--retry-failed", action="store_true",
                   help="retrain only experts whose metrics.json has retain=false")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan and exit; train nothing")
    p.add_argument("--search", help="interactive: fuzzy-pick experts by substring")
    p.add_argument("--no-menu", action="store_true", help="non-interactive mode")
    args = p.parse_args()

    interactive = not args.no_menu

    # 1. registry location -> parse
    if args.registry:
        reg_path = args.registry
    elif interactive:
        reg_path = tui.ask("Path to merino_experts.json", "merino_experts.json")
    else:
        reg_path = "merino_experts.json"
    try:
        reg = Registry.load(reg_path)
    except RegistryError as exc:
        sys.exit(f"registry parse error: {exc}")
    print(reg.summary())

    # 2. provider
    if args.host:
        teacher = TeacherClient(host=args.host, port=args.port or DEFAULT_PORT,
                                model=args.teacher_model or DEFAULT_TEACHER_MODEL)
    elif interactive:
        teacher = menu_provider()
        if teacher is None:
            sys.exit("cancelled")
    else:
        teacher = TeacherClient(model=args.teacher_model or DEFAULT_TEACHER_MODEL)
    if not ensure_teacher_ok(teacher):
        if interactive and tui.confirm("Provider unreachable. Continue anyway?", False):
            pass
        elif not interactive:
            sys.exit("provider unreachable")

    # 3. quant
    if args.quant:
        quant = args.quant
    elif interactive:
        quant = menu_quant()
        if quant is None:
            sys.exit("cancelled")
    else:
        quant = "int4"
    print(f"Training at quant={quant} ({QUANT_CHOICES[quant]['desc']})")

    # 4. scope
    if args.area is not None:
        area = args.area
        levels = args.levels.split(",") if args.levels else None
    elif interactive:
        scope = menu_scope(reg)
        if scope is None:
            sys.exit("cancelled")
        area, levels = scope
    else:
        area, levels = None, None

    experts = reg.in_training_order(area=area, levels=levels)

    # scope refinements: --only, --retry-failed, --search
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        experts = [e for e in experts if e.id in wanted]
    if args.retry_failed:
        def _failed(e):
            mp = os.path.join(args.work_dir, e.slug, "metrics.json")
            if not os.path.exists(mp):
                return False
            with open(mp, encoding="utf-8") as fh:
                return not json.load(fh).get("retain", False)
        experts = [e for e in experts if _failed(e)]
    if args.search and interactive:
        e = ux.expert_picker("Pick an expert (type to filter):", experts)
        experts = [e] if e else []

    ux.banner(f"plan: {len(experts)} experts in training order "
              f"(areas/levels = ordering only)")
    for e in experts[:10]:
        print(f"  {e.training_order}  {e.id:<24} {e.name}")
    if len(experts) > 10:
        print(f"  ... +{len(experts) - 10} more")
    if args.dry_run:
        ux.ok(f"dry run: would train {len(experts)} experts at quant={quant}; "
              "nothing done.")
        return

    seeds_map = load_seeds_file(args.seeds_file) if args.seeds_file else AREA_SEEDS
    pipeline = DataPipeline(teacher, os.path.join(args.work_dir, "data"),
                            batch_size=args.batch_size)

    os.makedirs(args.work_dir, exist_ok=True)
    log_path = ux.open_log(args.work_dir)
    info(f"logging to {log_path}")
    ok, failed = 0, []
    total = len(experts)
    for i, expert in enumerate(experts, 1):
        if run_expert(expert, args, teacher, pipeline, seeds_map,
                      force=args.force, idx=i, total=total):
            ok += 1
        else:
            failed.append(expert.id)

    print(f"\nDone in {ux.elapsed()}. {ok} experts completed; "
          f"failed/skipped: {failed or 'none'}")
    print("Retention rule (registry design): keep an expert only if it shows a "
          "distinct, measurable contribution -> see runs/<expert>/metrics.json")
    print(f"Dashboard: {ux.bold('merino status')} | fix failures: "
          f"{ux.bold('merino train --retry-failed')}")
    ux.log(f"pipeline done: {ok} ok, {len(failed)} failed")

    # automatic virtual model: compute stats from the run and package the
    # tunnel .gguf so a drop-in model is ready without any manual step
    if ux.load_config().get("auto_gguf", True):
        try:
            import gguf as gguf_mod
            gguf_path, manifest = gguf_mod.build_tunnel(
                registry=args.registry, work_dir=args.work_dir,
                name="merino-moe", quant=quant,
                out_dir=os.path.abspath(args.work_dir))
            ux.ok(f"tunnel model auto-built: {gguf_path}")
            ux.info("drop it into LM Studio (or serve it): "
                    f"{ux.bold(gguf_path)}")
        except Exception as exc:
            ux.warn(f"auto tunnel export failed: {exc}")


if __name__ == "__main__":
    main()
