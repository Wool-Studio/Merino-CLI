#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""`merino` CLI.

    merino train          # full expert pipeline (run_pipeline.py)
    merino train-router   # full router training run (train_router.py)
    merino train-tune     # joint RL tuning of router + student (train_tune.py)
    merino route ...      # runtime router demo (routing.py)
    merino status         # dashboard: what's trained, retained, failed
    merino config         # show / reset saved config
    merino ask            # interactive query session through the router
    merino doctor [--fix] # diagnose & repair configs, registry, runs/ tree
    merino serve ...      # OpenAI-compatible server: tokenizer+router+experts
    merino export ...     # write a drop-in virtual-model folder

merino -v             # print version

All arguments are forwarded to the underlying script.
"""
import argparse
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# registry that ships next to the CLI; used when CWD has no merino_experts.json
SHIPPED_REGISTRY = os.path.join(HERE, "merino_experts.json")


def _registry_fallback(rest):
    """If no --registry was given and CWD lacks the registry, point at the
    copy shipped inside the cli folder so `./cli/merino ...` works from
    anywhere."""
    if not os.path.exists("merino_experts.json") and os.path.exists(SHIPPED_REGISTRY):
        has_flag = any(a in ("--registry",) or a.startswith("--registry=") for a in rest)
        if not has_flag:
            return ["--registry", SHIPPED_REGISTRY] + rest
    return rest

COMMANDS = {
    "train": "run_pipeline",
    "train-router": "train_router",
    "train-tune": "train_tune",
    "route": "routing",
    "serve": "serve",
}


def _fmt_pct(x):
    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) else "-"


def cmd_status(args):
    """Dashboard over the runs/ tree: experts, router, tune."""
    import ux
    ux.banner("merino status")
    wd = args.work_dir

    # experts
    reserved = {"tune", "data", "router"}
    expert_rows = []
    for name in sorted(os.listdir(wd)) if os.path.isdir(wd) else []:
        if name in reserved:
            continue
        mp = os.path.join(wd, name, "metrics.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as fh:
                m = json.load(fh)
            expert_rows.append((name, m))
    kept = [r for r in expert_rows if r[1].get("retain")]
    dropped = [r for r in expert_rows if not r[1].get("retain")]
    accs = [r[1].get("holdout_answer_accuracy", 0) for r in expert_rows]
    ux.info(f"experts trained: {ux.green(str(len(kept)))} retained, "
            f"{ux.yellow(str(len(dropped)))} below threshold")
    if expert_rows:
        ux.info(f"mean holdout accuracy: {_fmt_pct(sum(accs) / len(accs))}")
    for name, m in expert_rows:
        mark = ux.green("KEEP") if m.get("retain") else ux.yellow("drop")
        ux.info(f"  {mark}  {name:<28} acc={_fmt_pct(m.get('holdout_answer_accuracy', 0))} "
                f"pairs={m.get('data_stats', {}).get('verified_pairs', '?')}")
    if dropped and not args.verbose:
        ux.warn(f"({len(dropped)} dropped experts hidden; use --verbose to list)")

    # router
    rp = os.path.join(wd, "router_metrics.json")
    if os.path.exists(rp):
        with open(rp, encoding="utf-8") as fh:
            m = json.load(fh)
        mark = ux.green("KEEP") if m.get("retain") else ux.yellow("drop")
        ux.info(f"router: {mark} exact_acc={_fmt_pct(m.get('routing_exact_acc', 0))} "
                f"pairs={m.get('train_pairs', '?')}")
    else:
        ux.warn("router: not trained yet (merino train-router)")

    # runtime feedback (written by `merino serve` + POST /v1/feedback)
    fp = os.path.join(wd, "_feedback.jsonl")
    if os.path.exists(fp):
        scores = {}
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                    scores.setdefault(e["expert"], []).append(float(e["score"]))
                except Exception:
                    pass
        total = sum(len(v) for v in scores.values())
        if total:
            flagged = [(k, sum(v) / len(v), len(v)) for k, v in sorted(scores.items())
                       if len(v) >= 3 and sum(v) / len(v) < 0.5]
            if flagged:
                ux.warn("runtime feedback: " + ", ".join(
                    f"{k} ({a:.2f}/{n})" for k, a, n in flagged) + " flagged")
            else:
                ux.info(f"runtime feedback: {total} rating(s), none flagged")

    # tune
    tp = os.path.join(wd, "tune", "metrics.json")
    if os.path.exists(tp):
        with open(tp, encoding="utf-8") as fh:
            m = json.load(fh)
        r, s = m.get("router", {}), m.get("student", {})
        ux.info(f"tune: router acc={_fmt_pct(r.get('holdout_accuracy', 0))} "
                f"student acc={_fmt_pct(s.get('holdout_accuracy', 0))} "
                f"merged_pairs={m.get('merged_qa_pairs', '?')}")
    else:
        ux.warn("tune: not run yet (merino train-tune)")

    if os.path.exists(os.path.join(wd, "merino.log")):
        ux.info(f"full log: {ux.dim(os.path.join(wd, 'merino.log'))}")


def cmd_config(args):
    import ux
    if args.reset:
        if os.path.exists(ux.CONFIG_PATH):
            os.remove(ux.CONFIG_PATH)
        ux.ok("config reset")
        return
    cfg = ux.load_config()
    if not cfg:
        ux.info("no saved config yet — run a train menu once and it persists.")
        return
    ux.banner("saved config (merino_config.json)")
    for k, v in cfg.items():
        ux.info(f"{k:<16} = {v}")


def cmd_export(args):
    """Write a drop-in virtual-model folder: config.json + manifest + README.

    Point any merino-compatible loader (merino serve, or a models folder that
    your app's config references) at this folder instead of a GGUF/Safetensors
    model -- the 'model' is really tokenizer + router + experts.
    """
    import json
    import ux
    from registry_parser import Registry

    ux.banner("merino export")
    if args.out != "merino-moe" and os.path.exists(args.out):
        ux.err(f"{args.out}/ already exists; pick --out or move it")
        sys.exit(1)

    registry = args.registry if os.path.exists(args.registry) else \
        (SHIPPED_REGISTRY if os.path.exists(SHIPPED_REGISTRY) else args.registry)
    reg = Registry.load(registry)

    # which experts are retained? (metrics decide; fall back to all)
    retained = []
    for e in reg.experts:
        mp = os.path.join(args.work_dir, e.slug, "metrics.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as fh:
                if json.load(fh).get("retain"):
                    retained.append(e.id)

    base_model = args.base_model
    if not base_model:
        cfg = ux.load_config()
        base_model = cfg.get("student_model") or cfg.get("teacher_model") \
            or "Qwen/Qwen4-35B-A3B"

    manifest = {
        "format": "merino-virtual-model", "version": 1,
        "name": args.name,
        "base_model": base_model,
        "tokenizer": base_model,
        "quant": args.quant,
        "registry": os.path.abspath(registry),
        "work_dir": os.path.abspath(args.work_dir),
        "router_dir": os.path.join(os.path.abspath(args.work_dir), "router"),
        "student_dir": os.path.join(os.path.abspath(args.work_dir), "tune", "student"),
        "retained_experts": retained,
        "max_experts": 4,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({"model_type": "merino-virtual", "architectures":
                   ["MerinoMoEForCausalLM"], "base_model": base_model,
                   "manifest": "merino_manifest.json"}, fh, indent=2)
    with open(os.path.join(args.out, "merino_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(f"""# {args.name} — virtual merino model

This is not a weight file. It is a routing manifest: tokenizer + trained MoE
router + {len(retained)} retained expert adapters (+ tuned student composer, if
present) from `{manifest['work_dir']}`.

Serve it:

    merino serve --model-dir {args.out} --port 8899

Then point any OpenAI-compatible client at:

    http://localhost:8899/v1   (model id: {args.name})
""")
    ux.ok(f"wrote {args.out}/ (config.json, merino_manifest.json, README.md)")
    ux.info(f"retained experts: {len(retained)}  base: {base_model}  quant: {args.quant}")
    ux.info(f"serve it:  merino serve --model-dir {args.out}")


def cmd_ask(args):
    """Interactive, TURN-AWARE query session through the trained stack.

    Within a turn the same expert set stays active; a new topic re-routes,
    and the next turn's experts are prepped in the background.
    """
    import ux
    from serve import MerinoEngine
    try:
        engine = MerinoEngine(args.registry, args.base_model,
                              router_dir=args.router_dir, quant="int4")
        engine.load()
    except Exception as exc:
        ux.err(f"stack unavailable: {exc}")
        ux.info("train it first: merino train (experts), then merino train-router")
        return
    ux.banner("merino ask — type a question, 'q' to quit")
    ux.info(ux.dim("turns: follow-ups keep the expert set; new topics re-route"))
    session = "ask"
    while True:
        try:
            q = input(f"{ux.cyan('?')} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("q", "quit", "exit"):
            break
        res = engine.answer_turn(session, q)
        marker = (ux.yellow(f"new turn {res['turn_id']}") if res["turn_switched"]
                  else ux.green(f"turn {res['turn_id']}")
                  + ux.dim(f" ({res['turn_reason']})"))
        pre = (ux.dim(f"  [prepped next: {', '.join(res['preloaded_next'])}]")
               if res["preloaded_next"] else "")
        print(f"{ux.cyan('->')} {marker}  activated: "
              f"{ux.green(', '.join(res['activated_experts']) or 'none')}{pre}")
        print(f"   {res['answer']}")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] in ("-v", "--version"):
        from version import MERINO_VERSION
        print(f"merino {MERINO_VERSION}")
        return
    # forward `merino <cmd> -h/--help` straight to the subcommand's own parser
    # (top-level argparse would otherwise swallow it and print this help)
    if len(sys.argv) >= 2 and sys.argv[1] in COMMANDS \
            and any(a in ("-h", "--help") for a in sys.argv[2:]):
        module = COMMANDS[sys.argv[1]]
        rest = [a for a in sys.argv[2:] if a not in ("-h", "--help")] or ["--help"]
        sys.argv = [module] + _registry_fallback(rest)
        runpy.run_module(module, run_name="__main__")
        return

    parser = argparse.ArgumentParser(prog="merino", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=list(COMMANDS) + ["status", "config", "ask", "doctor", "export"])
    args, rest = parser.parse_known_args()
    if args.command == "status":
        ap = argparse.ArgumentParser(prog="merino status")
        ap.add_argument("--work-dir", default="runs")
        ap.add_argument("--verbose", action="store_true")
        cmd_status(ap.parse_args(rest))
        return
    if args.command == "config":
        ap = argparse.ArgumentParser(prog="merino config")
        ap.add_argument("--reset", action="store_true")
        cmd_config(ap.parse_args(rest))
        return
    if args.command == "export":
        ap = argparse.ArgumentParser(prog="merino export")
        ap.add_argument("--out", default="merino-moe", help="folder to write")
        ap.add_argument("--name", default="merino-moe")
        ap.add_argument("--registry", default="merino_experts.json")
        ap.add_argument("--work-dir", default="runs")
        ap.add_argument("--base-model", default=None,
                        help="defaults to the trained student/router base")
        ap.add_argument("--quant", default="int4")
        export_args = ap.parse_args(rest)
        cmd_export(export_args)
        return
    if args.command == "doctor":
        import doctor as doctor_mod
        ap = argparse.ArgumentParser(prog="merino doctor")
        ap.add_argument("--registry",
                        default=SHIPPED_REGISTRY if os.path.exists(SHIPPED_REGISTRY)
                        else "merino_experts.json")
        ap.add_argument("--work-dir", default="runs")
        ap.add_argument("--fix", action="store_true")
        dargs = ap.parse_args(rest)
        sys.exit(doctor_mod.Doctor(dargs.registry, dargs.work_dir, dargs.fix).run())
    if args.command == "ask":
        ap = argparse.ArgumentParser(prog="merino ask")
        ap.add_argument("--registry",
                        default=SHIPPED_REGISTRY if os.path.exists(SHIPPED_REGISTRY)
                        else "merino_experts.json")
        ap.add_argument("--base-model", default=None)
        ap.add_argument("--router-dir", default=os.path.join("runs", "router"))
        cmd_ask(ap.parse_args(rest))
        return
    module = COMMANDS[args.command]
    sys.argv = [module] + _registry_fallback(rest)
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
