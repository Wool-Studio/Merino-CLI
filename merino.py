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
    merino config         # interactive menu: import expert, swap router, max experts
    merino ask            # interactive query session through the router
    merino doctor [--fix] # diagnose & repair configs, registry, runs/ tree
    merino serve ...      # OpenAI-compatible server: tokenizer+router+experts
    merino export ...     # write a drop-in virtual-model folder
    merino gguf ...       # package the stack as a GGUF tunnel + drop-in zip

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


def _cfg_show():
    import ux
    cfg = ux.load_config()
    if not cfg:
        ux.info("no saved config yet — run a train menu once and it persists.")
        return
    ux.banner("saved config (merino_config.json)")
    for k, v in cfg.items():
        ux.info(f"{k:<16} = {v}")


def _cfg_include_expert():
    """Import a downloaded/exported expert folder into runs/, replacing any
    old copy of the same expert."""
    import shutil
    import tui
    import ux
    src = tui.ask("Folder of the downloaded expert",
                 ux.load_config().get("last_expert_dir", ""))
    if not src:
        return
    src = os.path.abspath(os.path.expanduser(src))
    if not os.path.isdir(src):
        ux.err(f"not a directory: {src}")
        return
    markers = ("adapters", "adapter_config.json", "metrics.json", "merino_expert.json")
    if not any(os.path.exists(os.path.join(src, m)) for m in markers):
        ux.warn("no adapters/ or metrics.json found in that folder")
        if not tui.confirm("Import it anyway?", False):
            return
    slug = os.path.basename(src.rstrip("/\\")).lower().replace("_", "-")
    dst = os.path.join(ux.load_config().get("work_dir", "runs"), slug)
    if os.path.isdir(dst):
        ux.warn(f"old copy already at {dst} — it gets deleted and replaced")
        if not tui.confirm("Delete the old copy and replace it?", True):
            return
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copytree(src, dst)
    imported = ux.load_config().get("imported_experts", [])
    if slug not in imported:
        imported.append(slug)
    ux.save_config(work_dir=os.path.dirname(dst) or "runs",
                   last_expert_dir=src, imported_experts=imported)
    ux.ok(f"expert '{slug}' imported into {dst}")


def _cfg_swap_router():
    """Point serving (merino serve / exported models) at a different router."""
    import tui
    import ux
    cfg = ux.load_config()
    current = cfg.get("router_dir", os.path.join(cfg.get("work_dir", "runs"), "router"))
    pick = tui.ask("New router directory", current)
    if not pick:
        return
    pick = os.path.abspath(os.path.expanduser(pick))
    if not os.path.isdir(pick):
        ux.warn(f"{pick} does not exist yet — saving anyway "
                "(it must exist when serving)")
    elif not os.path.isdir(os.path.join(pick, "adapters")):
        ux.warn(f"no adapters/ inside {pick} — router may be untrained")
    ux.save_config(router_dir=pick)
    ux.ok(f"router swapped -> {pick}")
    ux.info("takes effect on the next merino serve")


def _cfg_max_experts():
    """Cap how many experts the router may activate at once."""
    import tui
    import ux
    cfg = ux.load_config()
    cur = str(cfg.get("max_experts", 4))

    def valid(s):
        return s.isdigit() and 1 <= int(s) <= 500

    pick = tui.ask("Max experts activated at once", cur, validator=valid)
    if not pick or not pick.isdigit():
        return
    ux.save_config(max_experts=int(pick))
    ux.ok(f"max experts = {pick} (applies to merino serve and exported models)")


# ---------------- train config submenu ----------------

# reward rules that actually feed the RL trainers (name -> where it's used).
# Any other name the user adds is stored but has no effect yet.
_REWARD_KNOBS = {
    "max_ratio": "answer-length sprawl limit (expert RL; default 2.5)",
    "verbose_penalty": "reward for sprawling answers (expert RL; default -0.5)",
    "partial_credit": "partial routing credit (router RL; default 0.6)",
    "bloat_penalty": "penalty per extra activated expert (router RL; default 0.2)",
}

_AREA_PREFIX = {"coding": "CODING", "math": "MATH", "language": "LANGUAGE",
                "knowledge": "KNOWLEDGE", "general_reasoning": "GENERAL_REASONING"}


def _cfg_quant():
    """Quantization for training — same menu the train pipeline uses."""
    import tui
    import ux
    from train_expert import QUANT_CHOICES

    keys = list(QUANT_CHOICES)
    labels = [f"{k.upper():<6} {QUANT_CHOICES[k]['desc']}" for k in keys]
    saved = ux.load_config().get("quant", "int4")
    default = keys.index(saved) if saved in keys else 0
    pick = tui.arrow_menu("Number type (quantization to train at):", labels,
                          default=default)
    if pick is None:
        return
    ux.save_config(quant=keys[labels.index(pick)])
    ux.ok(f"quant = {keys[labels.index(pick)]} (train pipeline prefills from it)")


def _cfg_rl_rewards():
    """RL reward rules: name a rule, give its reward/value."""
    import tui
    import ux

    while True:
        rules = ux.load_config().get("rl_rewards", {})
        listed = [f"{k} = {v}" for k, v in rules.items()] or ["(no rules yet)"]
        sub = ["Add rule (name + reward value)",
               "Remove rule",
               "List rules"] + listed + ["Back"]
        pick = tui.arrow_menu(f"RL rewards ({len(rules)} rules):", sub)
        if pick is None or pick == "Back":
            return
        if pick == "Add rule (name + reward value)":
            name = tui.ask("Rule name", "",
                           validator=lambda s: bool(s.strip()))
            if not name:
                continue

            def valid_reward(s):
                try:
                    float(s)
                    return True
                except ValueError:
                    return False

            value = tui.ask("Reward value", "1.0", validator=valid_reward)
            if value is None:
                continue
            rules = ux.load_config().get("rl_rewards", {})
            rules[name.strip()] = float(value)
            ux.save_config(rl_rewards=rules)
            hint = _REWARD_KNOBS.get(name.strip())
            ux.ok(f"rule '{name.strip()}' -> {float(value)}")
            if hint:
                ux.info(f"wired: {hint}")
            else:
                ux.warn("unknown rule name — stored, but no trainer reads it "
                        "yet (known: " + ", ".join(_REWARD_KNOBS) + ")")
        elif pick == "Remove rule":
            if not rules:
                ux.info("no rules to remove")
                continue
            names = list(rules)
            rm = tui.arrow_menu("Remove which rule?", names)
            if rm and rm in rules:
                del rules[rm]
                ux.save_config(rl_rewards=rules)
                ux.ok(f"removed '{rm}'")
        else:
            k, v = pick.split(" = ", 1)
            ux.info(f"{k} = {v}  ({_REWARD_KNOBS.get(k, 'not wired yet')})")


def _registry_path():
    import ux
    p = ux.load_config().get("registry_path") or "merino_experts.json"
    return os.path.abspath(os.path.expanduser(p))


def _load_registry_raw(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            pass
    return {"schema_version": "1.0", "project": "Merino",
            "description": "", "design_rules": [], "counts": {}, "experts": []}


def _save_registry_raw(path, raw):
    from registry_parser import Registry
    raw["counts"] = dict(raw.get("counts") or {}, total_experts=len(raw["experts"]))
    # validate before writing so a bad edit can't corrupt the registry.
    # (an emptied registry is allowed — the parser requires >=1 expert,
    # which is a training-time rule, not an editing-time one)
    if raw.get("experts"):
        tmp_check = path + ".check"
        with open(tmp_check, "w", encoding="utf-8") as fh:
            json.dump(raw, fh, indent=2)
        try:
            Registry.load(tmp_check)
        finally:
            os.remove(tmp_check)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(raw, fh, indent=2)
    os.replace(tmp, path)


def _cfg_experts():
    """Edit the expert registry: add / list / remove entries."""
    import tui
    import ux
    from registry_parser import VALID_AREAS

    while True:
        path = _registry_path()
        raw = _load_registry_raw(path)
        experts = raw.get("experts", [])
        listing = [f"{e['id']:<24} [{e['training_priority']}] {e['name']}"
                   for e in experts] or ["(registry is empty)"]
        sub = ([f"Add expert ({len(experts)} in registry)", "Remove expert",
                "List experts", f"Registry: {path}", "Back"] + listing)
        pick = tui.arrow_menu("Experts list:", sub)
        if pick is None or pick == "Back":
            return
        if pick.startswith("Add expert"):
            name = tui.ask("Expert name", "")
            if not name:
                continue
            job = tui.ask("Job (what it does / responsibility)", "")
            area = tui.arrow_menu("Area:", sorted(VALID_AREAS))
            if not area:
                continue
            level = tui.arrow_menu("Urgency (training priority):",
                                   [f"L{i}" + ("  (most urgent)" if i == 1 else
                                                "  (least urgent)" if i == 5 else "")
                                    for i in range(1, 6)])
            if not level:
                continue
            objective = tui.ask("Training objective", "")
            evaluation = tui.ask("Evaluation method", "")
            status = tui.ask("Status", "pending")

            prefix = _AREA_PREFIX.get(area, area.upper())
            existing = {e["id"] for e in experts}
            n = 1
            while f"{prefix}-{level[0:2]}-{n:02d}" in existing:
                n += 1
            order = max([int(e.get("training_order", 0)) for e in experts] or [0]) + 1
            experts.append({
                "id": f"{prefix}-{level[0:2]}-{n:02d}", "name": name, "area": area,
                "training_priority": level[:2], "training_order": order,
                "responsibility": job, "training_objective": objective,
                "evaluation": evaluation, "status": status or "pending",
            })
            raw["experts"] = experts
            try:
                _save_registry_raw(path, raw)
            except Exception as exc:
                ux.err(f"registry rejected the new expert: {exc}")
                continue
            ux.save_config(registry_path=path)
            ux.ok(f"added {experts[-1]['id']} to {path}")
        elif pick == "Remove expert":
            if not experts:
                ux.info("registry is empty")
                continue
            rm = tui.arrow_menu("Remove which expert?", listing)
            if rm and rm in listing:
                idx = listing.index(rm)
                experts.pop(idx)
                raw["experts"] = experts
                try:
                    _save_registry_raw(path, raw)
                except Exception as exc:
                    ux.err(f"registry rejected the edit: {exc}")
                    continue
                ux.ok(f"removed expert #{idx + 1}")
        elif pick == "List experts":
            for line in listing:
                ux.info(line)
        elif pick.startswith("Registry:"):
            new = tui.ask("Registry path", path)
            if new:
                ux.save_config(registry_path=os.path.abspath(os.path.expanduser(new)))
                ux.ok(f"registry path -> {new}")


def _cfg_train_config():
    """Sub-menu: quant, RL rewards, experts list, auto tunnel export."""
    import tui
    import ux

    auto_label = ("Automatic tunnel export: ON"
                  if ux.load_config().get("auto_gguf", True) else
                  "Automatic tunnel export: OFF")
    menu = [
        "Number type            (INT4 / INT8 / BF16 quantization)",
        "RL rewards             (rule name + reward value)",
        "Experts list           (add / remove registry experts)",
        auto_label,
        "Back",
    ]
    while True:
        pick = tui.arrow_menu("merino config — train config:", menu)
        if pick is None or pick == "Back":
            return
        if pick == menu[0]:
            _cfg_quant()
        elif pick == menu[1]:
            _cfg_rl_rewards()
        elif pick == menu[2]:
            _cfg_experts()
        elif pick.startswith("Automatic tunnel export"):
            cur = ux.load_config().get("auto_gguf", True)
            ux.save_config(auto_gguf=not cur)
            ux.ok(f"automatic tunnel export: {'ON' if not cur else 'OFF'}")


def cmd_config(args):
    import tui
    import ux
    if args.reset:
        if os.path.exists(ux.CONFIG_PATH):
            os.remove(ux.CONFIG_PATH)
        ux.ok("config reset")
        return
    if args.show:
        _cfg_show()
        return
    menu = [
        "Train config         (quant, RL rewards, experts list)",
        "Include new expert   (import a downloaded expert folder)",
        "Swap router          (serve from a different router)",
        "Max experts          (cap experts activated at once)",
        "Show saved config",
        "Reset config",
        "Exit",
    ]
    while True:
        pick = tui.arrow_menu("merino config — choose an action:", menu)
        if pick is None or pick == menu[-1]:
            break
        if pick == menu[0]:
            _cfg_train_config()
        elif pick == menu[1]:
            _cfg_include_expert()
        elif pick == menu[2]:
            _cfg_swap_router()
        elif pick == menu[3]:
            _cfg_max_experts()
        elif pick == menu[4]:
            _cfg_show()
        elif pick == menu[5]:
            if tui.confirm("Wipe merino_config.json?", False):
                if os.path.exists(ux.CONFIG_PATH):
                    os.remove(ux.CONFIG_PATH)
                ux.ok("config reset")


def _resolve_registry(registry_arg):
    if os.path.exists(registry_arg):
        return registry_arg
    if os.path.exists(SHIPPED_REGISTRY):
        return SHIPPED_REGISTRY
    return registry_arg


def _build_manifest(name, registry, work_dir, base_model, quant):
    """Shared manifest builder for `merino export` and `merino gguf`.

    Delegates to gguf.build_manifest, which also computes live stats
    (retained/dropped, router + student state, data volume) into the manifest.
    """
    import gguf
    return gguf.build_manifest(name, _resolve_registry(registry), work_dir,
                               base_model, quant)


def cmd_export(args):
    """Write a drop-in virtual-model folder: config.json + manifest + README.

    Point any merino-compatible loader (merino serve, or a models folder that
    your app's config references) at this folder instead of a GGUF/Safetensors
    model -- the 'model' is really tokenizer + router + experts.
    """
    import ux

    ux.banner("merino export")
    if args.out != "merino-moe" and os.path.exists(args.out):
        ux.err(f"{args.out}/ already exists; pick --out or move it")
        sys.exit(1)

    manifest = _build_manifest(args.name, args.registry, args.work_dir,
                               args.base_model, args.quant)
    base_model = manifest["base_model"]
    retained = manifest["retained_experts"]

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
    ux.info(f"max experts: {manifest['max_experts']}  router: {manifest['router_dir']}")
    ux.info(f"serve it:  merino serve --model-dir {args.out}")


def cmd_gguf(args):
    """Package the trained stack as a GGUF tunnel model + drop-in zip.

    The .gguf is a real GGUF v3 container whose metadata carries the merino
    manifest (tokenizer + router + experts blueprint). merino serve can load
    it directly; the zip bundles it with launchers and an LM Studio readme so
    it can be unzipped straight into a models directory.
    """
    import gguf
    import ux

    ux.banner("merino gguf")
    if args.model_dir:
        mpath = os.path.join(args.model_dir, "merino_manifest.json")
        if not os.path.exists(mpath):
            ux.err(f"{mpath} not found — pass an exported folder or a runs/ tree")
            sys.exit(1)
        with open(mpath, encoding="utf-8") as fh:
            manifest = json.load(fh)
    else:
        manifest = _build_manifest(args.name, args.registry, args.work_dir,
                                   args.base_model, args.quant)
    if args.max_experts:
        manifest["max_experts"] = int(args.max_experts)

    os.makedirs(args.out_dir, exist_ok=True)
    gguf_path = os.path.join(args.out_dir, f"{args.name}.gguf")
    gguf.write_tunnel(gguf_path, manifest, endpoint=args.endpoint)
    info = gguf.read_gguf(gguf_path)
    ux.ok(f"wrote tunnel model {gguf_path} "
          f"(GGUF v{info['version']}, {len(info['metadata'])} metadata keys)")

    if not args.no_zip:
        zip_path = os.path.join(args.out_dir, f"{args.name}-gguf.zip")
        entries = gguf.package_dropin_zip(zip_path, gguf_path, manifest,
                                          endpoint=args.endpoint)
        ux.ok(f"packaged {zip_path} ({len(entries)} files: gguf + "
              "launchers + LM Studio readme; expert details stay hidden "
              "inside the encoded gguf blob)")

    ux.info(f"retained experts: {len(manifest['retained_experts'])}  "
            f"base: {manifest['base_model']}  quant: {manifest['quant']}")
    ux.info(f"max experts: {manifest['max_experts']}  endpoint: {args.endpoint}")
    ux.info(f"serve it:  merino serve --model-dir {gguf_path}")
    ux.info("drop-in:   unzip the zip into your app's models directory "
            "(LM Studio: ~/.lmstudio/models/) and run start-tunnel.sh")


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
    parser.add_argument("command", choices=list(COMMANDS) + ["status", "config", "ask", "doctor", "export", "gguf"])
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
        ap.add_argument("--show", action="store_true",
                        help="print the saved config and exit (no menu)")
        cmd_config(ap.parse_args(rest))
        return
    if args.command == "gguf":
        ap = argparse.ArgumentParser(prog="merino gguf")
        ap.add_argument("--name", default="merino-moe")
        ap.add_argument("--registry", default="merino_experts.json")
        ap.add_argument("--work-dir", default="runs")
        ap.add_argument("--base-model", default=None)
        ap.add_argument("--quant", default="int4")
        ap.add_argument("--model-dir", default=None,
                        help="reuse an exported virtual-model folder's manifest")
        ap.add_argument("--max-experts", type=int, default=0)
        ap.add_argument("--endpoint", default="http://localhost:8899/v1")
        ap.add_argument("--out-dir", default=".")
        ap.add_argument("--no-zip", action="store_true")
        cmd_gguf(ap.parse_args(rest))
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
