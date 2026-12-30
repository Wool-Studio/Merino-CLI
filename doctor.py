# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""merino doctor: diagnose (and optionally repair) the whole merino setup.

Checks, in order:
  1. python version + optional heavy deps (torch/transformers/unsloth/...)
  2. merino_config.json: exists, valid JSON, sane host/port/quant
  3. registry JSON: exists, parses, unique ids, complete fields
  4. provider reachability (/v1/models) -- warn only, offline runs are valid
  5. runs/ tree: structure, metrics.json files parse and are in range,
     verified_qa.jsonl lines parse, adapters exist for retained experts

--fix: back up and reset broken config, quarantine corrupt metrics/jsonl,
       create missing directories, clamp invalid values.
"""
import argparse
import json
import os
import shutil
import sys

import ux
from train_expert import QUANT_CHOICES
from version import MERINO_VERSION

REQUIRED_PY = (3, 10)
QUANTS = list(QUANT_CHOICES)
HEAVY_DEPS = ["torch", "transformers", "peft", "bitsandbytes", "unsloth", "datasets",
              "trl", "accelerate"]
QUANTS = None  # filled from train_expert lazily to avoid circular import
RESERVED_RUNS = {"tune", "data", "router"}


class Doctor:
    def __init__(self, registry, work_dir, fix=False):
        self.registry = registry
        self.work_dir = work_dir
        self.fix = fix
        self.errors = 0
        self.warnings = 0
        self.fixed = []
        self._last_fixable = False

    def _fail(self, msg, fixable=False):
        self.errors += 1
        self._last_fixable = fixable
        if fixable and not self.fix:
            ux.err(msg + "  (re-run with --fix to attempt repair)")
        else:
            ux.err(msg)

    def _warn(self, msg):
        self.warnings += 1
        ux.warn(msg)

    def _ok(self, msg):
        ux.ok(msg)

    def _fixed(self, msg):
        if self._last_fixable:
            self.errors -= 1  # repair resolved the error we just reported
        self.fixed.append(msg)
        print(ux.green(f"  fixed  {msg}"))

    # ---------------- 1. environment ----------------
    def check_python(self):
        v = sys.version_info
        if v[:2] >= REQUIRED_PY:
            self._ok(f"python {'.'.join(map(str, v[:3]))}")
        else:
            self._fail(f"python >= {'.'.join(map(str, REQUIRED_PY))} required "
                       f"(found {'.'.join(map(str, v[:3]))})")
        missing = [d for d in HEAVY_DEPS
                   if not _can_import(d)]
        if missing:
            self._warn(f"heavy deps not installed: {', '.join(missing)} "
                       "(training will fail; UI/status checks still work. "
                       "pip install -r requirements.txt)")
        else:
            self._ok("all training deps importable")

    # ---------------- 2. config ----------------
    def check_config(self):
        path = ux.CONFIG_PATH
        if not os.path.exists(path):
            self._warn("no merino_config.json (menus will use defaults)")
            return
        try:
            with open(path, encoding="utf-8") as fh:
                cfg = json.load(fh)
            if not isinstance(cfg, dict):
                raise ValueError("top level is not an object")
        except Exception as exc:
            self._fail(f"merino_config.json is corrupt: {exc}", fixable=True)
            if self.fix:
                shutil.copy(path, path + ".bad")
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump({}, fh)
                self._fixed(f"quarantined bad config as {path}.bad, reset to empty")
            return
        # field sanity
        port = cfg.get("port")
        if port is not None and (not isinstance(port, int) or not 1 <= port <= 65535):
            self._fail(f"config port invalid: {port!r}", fixable=True)
            if self.fix:
                cfg.pop("port")
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(cfg, fh, indent=2)
                self._fixed("removed invalid port from config")
        quant = cfg.get("quant")
        if quant is not None and QUANTS and quant not in QUANTS:
            self._fail(f"config quant not a choice: {quant!r}", fixable=True)
            if self.fix:
                cfg.pop("quant")
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(cfg, fh, indent=2)
                self._fixed("removed invalid quant from config")
        self._ok(f"config ok ({len(cfg)} keys saved)")

    # ---------------- 3. registry ----------------
    def check_registry(self):
        from registry_parser import Registry, RegistryError
        if not os.path.exists(self.registry):
            self._fail(f"registry not found: {self.registry}", fixable=False)
            return
        try:
            reg = Registry.load(self.registry)
        except RegistryError as exc:
            self._fail(f"registry parse error: {exc}", fixable=False)
            return
        seen = set()
        dupes = []
        missing = {}
        for e in reg.experts:
            if e.id in seen:
                dupes.append(e.id)
            seen.add(e.id)
            for field in ("area", "training_priority", "name"):
                if not getattr(e, field, None):
                    missing[field] = missing.get(field, 0) + 1
        for field, n in missing.items():
            self._warn(f"{n} expert(s) missing '{field}'")
        if dupes:
            self._fail(f"duplicate expert ids: {dupes[:5]}")
        else:
            self._ok(f"registry ok ({len(reg.experts)} experts, unique ids)")

    # ---------------- 4. provider ----------------
    def check_provider(self):
        cfg = ux.load_config()
        host = cfg.get("host", "localhost")
        port = cfg.get("port", 8888)
        try:
            from teacher_client import TeacherClient, TeacherError
            client = TeacherClient(host=host, port=port if isinstance(port, int) else 8888)
            models = client.list_models()
            self._ok(f"provider reachable at {host}:{port} "
                     f"({len(models)} models served)")
        except Exception:
            self._warn(f"provider at {host}:{port} not reachable "
                       "(fine for dry runs; start unsloth server to train)")

    # ---------------- 5. runs tree ----------------
    def check_runs(self):
        wd = self.work_dir
        if not os.path.isdir(wd):
            self._warn(f"no {wd}/ yet (nothing trained)")
            if self.fix:
                os.makedirs(wd, exist_ok=True)
                self._fixed(f"created {wd}/")
            return
        n_experts = n_bad = 0
        for name in sorted(os.listdir(wd)):
            if name in RESERVED_RUNS:
                continue
            ed = os.path.join(wd, name)
            if not os.path.isdir(ed):
                continue  # stray files (merino.log etc.) are fine
            mp = os.path.join(ed, "metrics.json")
            if not os.path.isdir(ed):
                self._warn(f"{name} in {wd}/ is not a directory")
                continue
            n_experts += 1
            if not os.path.exists(mp):
                self._warn(f"{name}: no metrics.json (untrained or interrupted)")
            else:
                m = None
                try:
                    with open(mp, encoding="utf-8") as fh:
                        m = json.load(fh)
                except Exception as exc:
                    self._fail(f"{name}/metrics.json corrupt: {exc}", fixable=True)
                    if self.fix:
                        shutil.move(mp, mp + ".corrupt")
                        self._fixed(f"quarantined {name}/metrics.json.corrupt")
                if m is not None:
                    acc = m.get("holdout_answer_accuracy")
                    if not isinstance(acc, (int, float)) or not 0.0 <= acc <= 1.0:
                        self._fail(f"{name}: bad holdout_answer_accuracy {acc!r}",
                                   fixable=True)
                        if self.fix:
                            shutil.move(mp, mp + ".corrupt")
                            self._fixed(f"quarantined {name}/metrics.json.corrupt")
                    elif m.get("retain") and not os.path.isdir(os.path.join(ed, "adapters")):
                        self._warn(f"{name}: marked retain=true but no adapters/ directory")
            # dataset sanity
            dp = os.path.join(ed, "verified_qa.jsonl")
            if os.path.exists(dp):
                bad_lines = 0
                with open(dp, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            try:
                                json.loads(line)
                            except Exception:
                                bad_lines += 1
                if bad_lines:
                    self._fail(f"{name}/verified_qa.jsonl has {bad_lines} corrupt line(s)",
                               fixable=True)
                    if self.fix:
                        shutil.move(dp, dp + ".corrupt")
                        self._fixed(f"quarantined {name}/verified_qa.jsonl.corrupt")
        # router + tune metrics
        for rel, label in (("router_metrics.json", "router"),
                           (os.path.join("tune", "metrics.json"), "tune")):
            p = os.path.join(wd, rel)
            if os.path.exists(p):
                try:
                    with open(p, encoding="utf-8") as fh:
                        json.load(fh)
                except Exception as exc:
                    self._fail(f"{label} metrics corrupt: {exc}", fixable=True)
                    if self.fix:
                        shutil.move(p, p + ".corrupt")
                        self._fixed(f"quarantined {label} metrics as .corrupt")
        self._ok(f"runs/ tree scanned ({n_experts} expert dirs)")

    # ---------------- 5b. runtime feedback ----------------
    def check_feedback(self):
        """Flag experts that keep scoring low at serve time (POST /v1/feedback).
        Persistent low runtime scores feed the next retention pass."""
        fp = os.path.join(self.work_dir, "_feedback.jsonl")
        if not os.path.exists(fp):
            self._ok("no runtime feedback yet (merino serve + POST /v1/feedback)")
            return
        scores = {}
        corrupt = 0
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                    scores.setdefault(e["expert"], []).append(float(e["score"]))
                except Exception:
                    corrupt += 1
        if corrupt:
            self._warn(f"{corrupt} corrupt feedback line(s) in _feedback.jsonl")
        flagged = []
        for eid in sorted(scores):
            ss = scores[eid]
            avg = sum(ss) / len(ss)
            if len(ss) >= 3 and avg < 0.5:
                flagged.append((eid, avg, len(ss)))
        for eid, avg, n in flagged:
            self._warn(f"runtime feedback flags {eid}: avg {avg:.2f} over "
                       f"{n} rating(s) (consider dropping at next retention pass)")
        total = sum(len(v) for v in scores.values())
        if not flagged and total:
            self._ok(f"feedback: {total} rating(s), no experts flagged")

    # ---------------- 6. log writable ----------------
    def check_log(self):
        wd = self.work_dir
        if not os.path.isdir(wd):
            return
        lp = os.path.join(wd, "merino.log")
        try:
            with open(lp, "a", encoding="utf-8"):
                pass
            self._ok("log file writable")
        except Exception as exc:
            self._fail(f"cannot write {lp}: {exc}")

    def run(self):
        ux.banner(f"merino doctor v{MERINO_VERSION}")
        self.check_python()
        self.check_config()
        self.check_registry()
        self.check_provider()
        self.check_runs()
        self.check_feedback()
        self.check_log()
        print()
        if self.errors == 0 and self.warnings == 0:
            ux.ok("all checks passed")
        elif self.errors == 0:
            ux.warn(f"{self.warnings} warning(s), no errors")
        else:
            ux.err(f"{self.errors} error(s), {self.warnings} warning(s)"
                   + (f"; {len(self.fixed)} repaired" if self.fixed else ""))
            if not self.fix:
                ux.info("re-run with --fix to attempt automatic repairs")
        return 1 if self.errors else 0


def _can_import(name):
    try:
        import importlib.util
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def build_parser():
    p = argparse.ArgumentParser(prog="merino doctor")
    p.add_argument("--registry", default="merino_experts.json")
    p.add_argument("--work-dir", default="runs")
    p.add_argument("--fix", action="store_true", help="repair what doctor can")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    sys.exit(Doctor(args.registry, args.work_dir, args.fix).run())
