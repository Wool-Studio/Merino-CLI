# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""Router support: data format, RL reward, and the runtime router.

The router is the registry's separate MoE-router component (not counted as one
of the registry's experts). It selects which experts to activate for a query and may
combine ANY compatible experts regardless of training-priority group.

Routing data follows the same discipline as expert data: teacher proposals ->
independent verification -> multiple corroborating checks (empirically, by
actually running candidate experts) -> teacher monitoring and stop-call.
"""
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List

from train_expert import normalize, _numeric_match

ID_RE = re.compile(r"\b([A-Z][A-Z_]+)-L([1-5])-(\d{2})\b")


@dataclass
class RoutingPair:
    query: str
    experts: List[str]
    reference_answer: str
    sources: List[str] = field(default_factory=list)
    verified: bool = False
    rationale: str = ""  # provenance only; never trained on

    def as_dict(self) -> dict:
        return {
            "query": self.query, "experts": self.experts,
            "reference_answer": self.reference_answer, "sources": self.sources,
            "verified": self.verified, "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RoutingPair":
        return cls(
            query=str(d["query"]), experts=list(d.get("experts", [])),
            reference_answer=str(d.get("reference_answer", "")),
            sources=list(d.get("sources", [])),
            verified=bool(d.get("verified", False)),
            rationale=str(d.get("rationale", "")))


def valid_expert_ids(registry) -> set:
    return {e.id for e in registry.experts}


def expert_catalog(registry) -> list:
    return [{"id": e.id, "name": e.name, "area": e.area,
             "level": e.training_priority,
             "responsibility": e.responsibility} for e in registry.experts]


def parse_routing(text: str, valid_ids) -> List[str]:
    """Extract valid expert IDs from a router completion, order-preserving."""
    ids = []
    for m in ID_RE.findall(text):
        eid = f"{m[0]}-L{m[1]}-{m[2]}"
        if eid in valid_ids and eid not in ids:
            ids.append(eid)
    return ids


def routing_reward_fn(gold_map: dict, valid_ids, partial_credit: float = None,
                      max_experts: int = None, bloat_penalty: float = None):
    """Reward for router completions.

    1.0 = exact set match with gold experts, partial Jaccard credit otherwise,
    0.0 if nothing parseable, and a penalty when the router activates too many
    experts (a router that activates everything is not a router).

    `merino config` -> Train config -> RL rewards can override partial_credit
    and bloat_penalty; max_experts falls back to the saved config too.
    """
    try:
        import ux
        rules = ux.load_config().get("rl_rewards", {}) or {}
    except Exception:
        rules = {}

    def _num(rules_key, default, cast=float):
        try:
            return cast(rules.get(rules_key, default))
        except (TypeError, ValueError):
            return cast(default)

    if partial_credit is None:
        partial_credit = _num("partial_credit", 0.6)
    if bloat_penalty is None:
        bloat_penalty = _num("bloat_penalty", 0.2)
    if max_experts is None:
        max_experts = _num("max_experts", 4, int)

    def reward_fn(prompts, completions, **kwargs):
        rewards = []
        for prompt, completion in zip(prompts, completions):
            gold = gold_map.get(normalize(prompt))
            preds = parse_routing(completion, valid_ids)
            if not gold or not preds:
                rewards.append(0.0)
                continue
            gold_set = set(gold)
            pred_set = set(preds)
            if pred_set == gold_set:
                rewards.append(1.0)
            else:
                union = gold_set | pred_set
                reward = partial_credit * len(gold_set & pred_set) / len(union)
                if len(pred_set) > max_experts:
                    reward -= bloat_penalty * (len(pred_set) - max_experts)
                rewards.append(max(0.0, reward))
        return rewards

    return reward_fn


def empirical_expert_check(query, reference_answer, expert_ids, base_model,
                           runs_dir, quant="int4", max_new_tokens=64):
    """'Multiple sources' check for routing, done empirically.

    Actually loads the base model plus each candidate expert's LoRA adapters
    (from a previous expert-training run) and counts how many independently
    reproduce the verified reference answer. Returns (count, {expert_id: bool}).
    """
    import torch
    from peft import PeftModel
    from train_expert import load_base

    model, tokenizer = load_base(base_model, quant)
    tokenizer.pad_token = tokenizer.eos_token
    results = {}
    for eid in expert_ids[:6]:
        slug = eid.lower().replace("_", "-")
        adapter_dir = os.path.join(runs_dir, slug, "adapters")
        active = None
        try:
            if os.path.isdir(adapter_dir):
                active = PeftModel.from_pretrained(model, adapter_dir)
            gen = (active if active is not None else model).generate(
                **tokenizer(query, return_tensors="pt").to(model.device),
                max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id)[0]
            text = tokenizer.decode(gen, skip_special_tokens=True)
            n = normalize(text)
            results[eid] = (n == normalize(reference_answer)
                            or _numeric_match(n, normalize(reference_answer)))
        except Exception:
            results[eid] = False
        finally:
            if active is not None:
                try:
                    active.unload()
                except Exception:
                    pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return sum(results.values()), results


class Router:
    """Runtime router: auto-runs the model and reports activated experts."""

    def __init__(self, registry_path, base_model, router_dir=None,
                 runs_dir="runs", quant="int4"):
        self.registry_path = registry_path
        self.base_model = base_model
        self.router_dir = router_dir
        self.runs_dir = runs_dir
        self.quant = quant
        self._loaded = None
        self._expert_cache = OrderedDict()   # slug -> PeftModel | None (no adapter)
        self.max_adapters = 8                # LRU cap: speculation can't leak memory

    def _load(self):
        from peft import PeftModel
        from registry_parser import Registry
        from train_expert import load_base

        reg = Registry.load(self.registry_path)
        base, tokenizer = load_base(self.base_model, self.quant)
        model = base
        adapter_dir = (os.path.join(self.router_dir, "adapters")
                       if self.router_dir else None)
        if adapter_dir and os.path.isdir(adapter_dir):
            model = PeftModel.from_pretrained(base, adapter_dir)
        self._loaded = (reg, model, tokenizer)
        return self._loaded

    def route(self, query: str) -> List[str]:
        """Return the expert IDs the router activates for this query."""
        reg, model, tokenizer = self._loaded or self._load()
        gen = model.generate(
            **tokenizer(query, return_tensors="pt").to(model.device),
            max_new_tokens=64, do_sample=False,
            pad_token_id=tokenizer.eos_token_id)[0]
        text = tokenizer.decode(gen, skip_special_tokens=True)
        return parse_routing(text, valid_expert_ids(reg))

    def expert_answer(self, query: str, expert_id: str,
                      max_new_tokens: int = 128) -> str:
        """Run one expert (student base + that expert's trained adapters if
        present, else the bare base) on the query."""
        reg, model, tokenizer = self._loaded or self._load()
        slug = expert_id.lower().replace("_", "-")
        cache_key = slug
        if cache_key not in self._expert_cache:
            from peft import PeftModel
            adapter_dir = os.path.join(self.runs_dir, slug, "adapters")
            active = (PeftModel.from_pretrained(model, adapter_dir)
                      if os.path.isdir(adapter_dir) else None)
            self._expert_cache[cache_key] = active
            self._evict_adapters()
        active_model = self._expert_cache[cache_key] or model
        gen = active_model.generate(
            **tokenizer(query, return_tensors="pt").to(model.device),
            max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id)[0]
        return tokenizer.decode(gen, skip_special_tokens=True).strip()

    def warm(self, expert_ids):
        """Pre-load adapters for these experts WITHOUT generating anything.

        Speculative next-turn preparation (see turns.TurnManager): warms
        PeftModel instances into the cache so a future expert_answer() on
        them skips the (slow) adapter load. Safe to call repeatedly and from
        a background thread.
        """
        from peft import PeftModel
        reg, model, tokenizer = self._loaded or self._load()
        for eid in expert_ids:
            slug = eid.lower().replace("_", "-")
            if slug in self._expert_cache:
                continue
            adapter_dir = os.path.join(self.runs_dir, slug, "adapters")
            self._expert_cache[slug] = (PeftModel.from_pretrained(model, adapter_dir)
                                        if os.path.isdir(adapter_dir) else None)
            self._evict_adapters()

    def _evict_adapters(self):
        """LRU-evict loaded adapters beyond max_adapters (None = bare base,
        which costs nothing extra and is never evicted)."""
        loaded = [k for k, v in self._expert_cache.items() if v is not None]
        while len(loaded) > self.max_adapters:
            oldest = loaded.pop(0)
            self._expert_cache.pop(oldest, None)

    def run(self, query: str) -> dict:
        """Full auto-run: route, execute the activated experts, report."""
        experts = self.route(query)
        answers = {eid: self.expert_answer(query, eid) for eid in experts}
        return {
            "query": query,
            "activated_experts": experts,
            "expert_answers": answers,
        }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Merino runtime router")
    p.add_argument("--registry", default="merino_experts.json")
    p.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--router-dir", default="runs/router")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--quant", default="int4", choices=["int4", "int8", "bf16"])
    p.add_argument("--query", required=True)
    args = p.parse_args()
    import json
    router = Router(args.registry, args.base_model, args.router_dir,
                    args.runs_dir, args.quant)
    print(json.dumps(router.run(args.query), indent=2))
