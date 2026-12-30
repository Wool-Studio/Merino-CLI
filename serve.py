# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""Merino compatibility layer: serve the trained stack as one model.

This is the "virtual model" layer. Point anything OpenAI-compatible at it
(curl, chat UIs, agent frameworks, llama.cpp-style tooling) and it answers
like a single model -- while internally running the real pipeline:

    tokenize -> Router (which experts?) -> activated experts answer
              -> composer (tuned student, or base) synthesizes the final answer

Two ways to start it:

  merino serve                          # from a trained runs/ tree
  merino serve --model-dir merino-moe   # from an exported virtual-model folder

`merino export` writes that folder (config.json + merino_manifest.json +
README) so it can be dropped into a models directory and carried around.

--fake runs the full HTTP surface with deterministic stub answers: no GPU,
no weights, used for demos and CI (and by the test suite).
"""
import json
import os
import signal
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from version import MERINO_VERSION

from routing import Router
from turns import TurnManager

DEFAULT_PORT = 8899  # teacher lives on 8888; keep serving separate
DEFAULT_MODEL_NAME = "merino-moe"
DEFAULT_CACHE_SIZE = 256
DEFAULT_PARALLEL = 4
DEFAULT_MAX_INFLIGHT = 32     # backpressure: in-flight requests before 503
ROUTE_CACHE_TTL = 120.0       # seconds a speculative route memo stays valid


def normalize_query(query: str) -> str:
    """Cache key: lowercase, collapse whitespace."""
    return " ".join(query.lower().split())


class LRUCache:
    """Bounded LRU cache: query -> answer result. Never grows unbounded."""

    def __init__(self, maxsize=DEFAULT_CACHE_SIZE):
        self.maxsize = maxsize
        self._d = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                self.hits += 1
                return self._d[key]
            self.misses += 1
            return None

    def put(self, key, value):
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)

    def stats(self):
        return {"enabled": True, "size": len(self._d), "max": self.maxsize,
                "hits": self.hits, "misses": self.misses}

    def clear(self):
        with self._lock:
            self._d.clear()


class MerinoEngine:
    """Tokenizer + router + experts + composer, loaded once, reused per query."""

    def __init__(self, registry_path, base_model, runs_dir="runs",
                 router_dir=None, student_dir=None, quant="int4", fake=False,
                 retained=None, cache_size=DEFAULT_CACHE_SIZE,
                 parallel=DEFAULT_PARALLEL, boundary_fn=None,
                 max_inflight=DEFAULT_MAX_INFLIGHT, max_experts=None):
        self.registry_path = registry_path
        self.base_model = base_model
        self.runs_dir = runs_dir
        self.router_dir = router_dir or os.path.join(runs_dir, "router")
        self.student_dir = student_dir or os.path.join(runs_dir, "tune", "student")
        self.quant = quant
        self.fake = fake
        # if set, the router may only activate these (retained) experts
        self.retained = set(retained) if retained else None
        # if set, the router may activate at most this many experts per query
        # (merino_config.json "max experts"; 0/None = uncapped)
        self.max_experts = int(max_experts) if max_experts else None
        self.router = None
        self.composer = None
        self.tokenizer = None
        self._lock = threading.Lock()
        # turn-aware routing: session state + speculative next-turn prep
        # (boundary_fn: optional router-assisted CONTINUE/NEW override)
        self.turns = TurnManager(self._spec_route, self._warm_experts, fake,
                                 boundary_fn=boundary_fn)
        # serving quality-of-architecture: bounded cache + parallel experts
        self.cache = LRUCache(cache_size) if cache_size else None
        self.parallel = max(1, int(parallel))
        # throughput layer: backpressure, single-flight, latency stats,
        # speculative-route memo, uptime
        self.max_inflight = max(1, int(max_inflight))
        self._inflight = threading.BoundedSemaphore(self.max_inflight)
        self._inflight_now = 0
        self._cnt_lock = threading.Lock()
        self._started = time.time()
        self._sf_lock = threading.Lock()
        self._sf = {}                       # single-flight: key -> {event, ...}
        self._stats_lock = threading.Lock()
        self._expert_stats = {}             # eid -> {calls, total_ms}
        self._route_cache = LRUCache(64)    # speculative-route memo (TTL-checked)
        self._fb_lock = threading.Lock()
        self._fb_path = os.path.join(self.runs_dir, "_feedback.jsonl")
        self.counters = {"requests": 0, "turn_switches": 0, "expert_errors": 0,
                         "cache_hits": 0, "cache_misses": 0, "feedback": 0,
                         "singleflight_waits": 0, "rejected_busy": 0}

    # ---------------- loading ----------------
    def load(self):
        if self.fake:
            self._load_fake()
            return self
        if self.router is None:
            self.router = Router(self.registry_path, self.base_model,
                                 router_dir=self.router_dir, runs_dir=self.runs_dir,
                                 quant=self.quant)
            reg, model, tokenizer = self.router._load()
            self.tokenizer = tokenizer
            # composer: the joint-tuned student if it exists, else the bare base
            if os.path.isdir(os.path.join(self.student_dir, "adapters")):
                from peft import PeftModel
                self.composer = PeftModel.from_pretrained(
                    model, os.path.join(self.student_dir, "adapters"))
        return self

    def _load_fake(self):
        from registry_parser import Registry
        reg = Registry.load(self.registry_path)
        self._fake_ids = {e.id for e in reg.experts}
        self._fake_areas = sorted({e.area for e in reg.experts})

    # ---------------- the pipeline ----------------
    def ensure_loaded(self):
        """Idempotent; safe to call from any entry point (server or library)."""
        if self.fake:
            if not hasattr(self, "_fake_ids"):
                with self._lock:
                    if not hasattr(self, "_fake_ids"):
                        self._load_fake()
            return self
        if self.router is None:
            with self._lock:
                if self.router is None:
                    self.load()
        return self

    def route(self, query: str):
        self.ensure_loaded()
        with self._lock:
            ids = (self._fake_route(query) if self.fake
                   else self.router.route(query))
        if self.retained:
            ids = [i for i in ids if i in self.retained]
        if self.max_experts:
            ids = ids[:self.max_experts]
        return ids

    def expert_answer(self, query: str, expert_id: str) -> str:
        self.ensure_loaded()
        t0 = time.perf_counter()
        # deliberate serialization: PEFT generation on a shared base model is
        # not thread-safe; correctness first, and single-flight + caching win
        # the throughput where it matters
        with self._lock:
            if self.fake:
                out = (f"[fake] {self.base_model} answer via {expert_id}: "
                       f"(stub for: {query[:60]})")
            else:
                out = self.router.expert_answer(query, expert_id)
        self._record_expert(expert_id, time.perf_counter() - t0)
        return out

    def _record_expert(self, expert_id, seconds):
        with self._stats_lock:
            st = self._expert_stats.setdefault(expert_id, {"calls": 0, "total_ms": 0.0})
            st["calls"] += 1
            st["total_ms"] += seconds * 1000.0

    def compose(self, query: str, expert_answers: dict) -> str:
        """Final synthesis. Tuned student gets the query + expert drafts;
        without it we fall back to concatenating the expert answers."""
        if not expert_answers:
            return "No experts were activated for this query; answering from the base model."
        if self.fake:
            parts = " | ".join(f"{k}: {v}" for k, v in expert_answers.items())
            return f"[fake] composed answer <- {parts}"
        if self.composer is None:
            return "\n\n".join(f"[{eid}]\n{ans}" for eid, ans in expert_answers.items())
        draft = "\n".join(f"[{eid}]: {ans}" for eid, ans in expert_answers.items())
        prompt = (f"User: {query}\n\nSpecialist drafts:\n{draft}\n\n"
                  "Write the final answer to the user's question using the drafts.")
        out = self.composer.generate(
            **self.tokenizer(prompt, return_tensors="pt").to(self.composer.device),
            max_new_tokens=256, do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id)[0]
        return self.tokenizer.decode(out, skip_special_tokens=True).strip()

    def answer(self, query: str) -> dict:
        """Stateless single-shot answer, with bounded caching."""
        self.counters["requests"] += 1
        key = normalize_query(query)
        if self.cache:
            hit = self.cache.get(key)
            if hit is not None:
                self.counters["cache_hits"] += 1
                return dict(hit, cached=True)
        # single-flight: concurrent identical queries compute ONCE
        result = self._singleflight(key, self._answer_uncached, query)
        if self.cache:
            self.cache.put(key, result)
            self.counters["cache_misses"] += 1
        return dict(result, cached=False)

    def _answer_uncached(self, query: str) -> dict:
        experts = self.route(query)
        answers, failed = self._run_experts(query, experts)
        self.counters["expert_errors"] += len(failed)
        if experts and not answers:
            # every activated expert failed -> fall back to the bare base model
            answer = self.base_answer(query)
        else:
            answer = self.compose(query, answers)
        return {"activated_experts": experts,
                "expert_answers": answers,
                "failed_experts": failed,
                "answer": answer}

    def _run_experts(self, query: str, expert_ids):
        """Run activated experts in parallel; collect failures, never raise."""
        answers, failed = {}, []
        ids = list(expert_ids)
        if not ids:
            return answers, failed
        if self.parallel <= 1 or len(ids) == 1:
            for eid in ids:
                try:
                    answers[eid] = self.expert_answer(query, eid)
                except Exception:
                    failed.append(eid)
            return answers, failed
        with ThreadPoolExecutor(max_workers=min(self.parallel, len(ids))) as ex:
            futs = {ex.submit(self.expert_answer, query, eid): eid for eid in ids}
            for fut, eid in futs.items():
                try:
                    answers[eid] = fut.result()
                except Exception:
                    failed.append(eid)
        return answers, failed

    def base_answer(self, query: str) -> str:
        """Fallback path: answer from the bare base model (no experts)."""
        if self.fake:
            return f"[fake] base-model answer: (stub for: {query[:60]})"
        self.ensure_loaded()
        reg, model, tokenizer = self.router._loaded or self.router._load()
        gen = model.generate(
            **tokenizer(query, return_tensors="pt").to(model.device),
            max_new_tokens=256, do_sample=False,
            pad_token_id=tokenizer.eos_token_id)[0]
        return tokenizer.decode(gen, skip_special_tokens=True).strip()

    def _warm_experts(self, expert_ids):
        """Pre-load adapters for the speculative next-turn set (real mode)."""
        if self.fake or self.router is None:
            return
        self.router.warm(expert_ids)

    def answer_turn(self, session_id: str, query: str) -> dict:
        """Turn-aware answering: keep the expert set within a turn, re-route
        only at turn boundaries, and prep the next turn's set in advance."""
        self.counters["requests"] += 1
        state = self.turns.process(session_id, query)
        if state.switched:
            self.counters["turn_switches"] += 1
        key = (session_id, state.turn_id, normalize_query(query))
        if self.cache:
            hit = self.cache.get(key)
            if hit is not None:
                self.counters["cache_hits"] += 1
                return dict(hit, cached=True)
        # single-flight: identical messages inside one turn compute once
        result = self._singleflight(key, self._answer_turn_uncached,
                                    session_id, state, query)
        if self.cache:
            self.cache.put(key, result)
            self.counters["cache_misses"] += 1
        return dict(result, cached=False)

    def _answer_turn_uncached(self, session_id, state, query):
        if state.active is None:
            state.active = self.route(query)
        answers, failed = self._run_experts(query, state.active)
        self.counters["expert_errors"] += len(failed)
        if state.active and not answers:
            answer = self.base_answer(query)
        else:
            answer = self.compose(query, answers)
        # prep the next turn BEFORE reporting, so the response always carries
        # what has been prepped for the upcoming boundary (sync in fake mode,
        # background in real mode)
        self.turns.speculate(state)
        return {"activated_experts": state.active,
                "expert_answers": answers,
                "failed_experts": failed,
                "answer": answer,
                "turn_id": state.turn_id,
                "turn_switched": state.switched,
                "turn_reason": state.last_reason,
                "preloaded_next": list(state.pending)}

    # ---------------- throughput layer ----------------
    def _singleflight(self, key, fn, *args):
        """Collapse concurrent identical calls into ONE computation; the rest
        wait on the result. Kills cache stampedes under load."""
        with self._sf_lock:
            ent = self._sf.get(key)
            leader = ent is None
            if leader:
                ent = {"event": threading.Event(), "result": None, "exc": None}
                self._sf[key] = ent
        if leader:
            try:
                ent["result"] = fn(*args)
            except BaseException as exc:
                ent["exc"] = exc
            finally:
                with self._sf_lock:
                    self._sf.pop(key, None)
                ent["event"].set()
        else:
            self.counters["singleflight_waits"] += 1
            ent["event"].wait(timeout=300)
        if ent["exc"] is not None:
            raise ent["exc"]
        return ent["result"]

    def _spec_route(self, text: str):
        """Routing for speculation, memoized: unchanged context within the
        TTL doesn't re-hit the router (real mode: an LLM call per speculate)."""
        key = normalize_query(text)
        now = time.time()
        ent = self._route_cache.get(key)
        if ent is not None and now - ent[0] < ROUTE_CACHE_TTL:
            return ent[1]
        ids = self.route(text)
        self._route_cache.put(key, (now, ids))
        return ids

    def acquire_slot(self) -> bool:
        """Backpressure: False when max_inflight requests are already running."""
        got = self._inflight.acquire(blocking=False)
        if got:
            with self._cnt_lock:
                self._inflight_now += 1
        else:
            self.counters["rejected_busy"] += 1
        return got

    def release_slot(self):
        with self._cnt_lock:
            self._inflight_now = max(0, self._inflight_now - 1)
        self._inflight.release()

    # ---------------- runtime feedback loop ----------------
    def feedback(self, expert_id, score, note="", session="", turn_id=None):
        """Record a runtime quality signal for one expert (0.0..1.0).
        Appended to runs/_feedback.jsonl; doctor/status flag persistently
        low scores, which feed the next retention pass."""
        entry = {"ts": time.time(), "expert": str(expert_id),
                 "score": float(score), "note": str(note)[:500]}
        if session:
            entry["session"] = str(session)
        if turn_id is not None:
            entry["turn_id"] = turn_id
        with self._fb_lock:
            os.makedirs(self.runs_dir, exist_ok=True)
            with open(self._fb_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
            self.counters["feedback"] += 1
        return entry

    def metrics(self) -> dict:
        """Snapshot for GET /metrics."""
        fb_count = 0
        try:
            with open(self._fb_path, encoding="utf-8") as fh:
                fb_count = sum(1 for line in fh if line.strip())
        except FileNotFoundError:
            pass
        with self._stats_lock:
            top = dict(sorted(self._expert_stats.items(),
                              key=lambda kv: -kv[1]["calls"])[:10])
        experts = {k: {"calls": v["calls"],
                       "avg_ms": round(v["total_ms"] / max(1, v["calls"]), 2)}
                   for k, v in top.items()}
        return {"requests": self.counters,
                "cache": self.cache.stats() if self.cache else {"enabled": False},
                "feedback_ratings": fb_count,
                "uptime_s": round(time.time() - self._started, 1),
                "in_flight": self._inflight_now,
                "max_inflight": self.max_inflight,
                "expert_stats": experts}

    # ---------------- fake internals ----------------
    _FAKE_KEYWORDS = {
        "coding": ("python", "code", "function", "bug", "script", "api",
                   "compile", "debug", "algorithm", "variable", "class", "loop"),
        "math": ("derivative", "integral", "equation", "solve", "calculus",
                 "algebra", "geometry", "probability", "plus", "minus",
                 "divided", "x^", "math", "sum of"),
        "language": ("translate", "grammar", "sentence", "paraphrase",
                     "language", "spell", "synonym"),
        "knowledge": ("capital", "president", "history", "who was", "when did",
                      "where is", "country", "science fact"),
        "general_reasoning": ("why", "logical", "infer", "pattern",
                              "analogy", "difference between", "deduce"),
    }

    def _fake_route(self, query):
        q = query.lower()
        scored = []
        for area in self._fake_areas:
            hits = sum(1 for k in self._FAKE_KEYWORDS.get(area, ()) if k in q)
            if area.replace("_", " ") in q or area in q:
                hits += 10
            scored.append((hits, area))
        scored.sort(reverse=True)
        hits, area = scored[0]
        if hits <= 0:
            return [sorted(self._fake_ids)[0]]  # no signal: deterministic default
        ids = [i for i in self._fake_ids
               if i.upper().startswith(area.upper().replace("_", "")[:6])]
        if self.retained:
            pref = [i for i in ids if i in self.retained]
            if pref:
                return pref[:2]
        return ids[:2]


def _engine_from_manifest(m):
    """Build a MerinoEngine from a virtual-model manifest dict."""
    return MerinoEngine(
        registry_path=m.get("registry", "merino_experts.json"),
        base_model=m.get("base_model", "Qwen/Qwen4-35B-A3B"),
        runs_dir=m.get("runs_dir") or m.get("work_dir", "runs"),
        router_dir=m.get("router_dir"),
        student_dir=m.get("student_dir"),
        quant=m.get("quant", "int4"),
        fake=bool(m.get("fake", False)),
        retained=m.get("retained_experts") or None,
        max_inflight=int(m.get("max_inflight", DEFAULT_MAX_INFLIGHT)),
        max_experts=int(m.get("max_experts") or 0) or None)


def build_engine_from_manifest(model_dir):
    """Read an exported virtual-model folder and build the engine from it."""
    manifest_path = os.path.join(model_dir, "merino_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    return _engine_from_manifest(m)


def build_engine_from_gguf(gguf_path):
    """Read a merino tunnel .gguf (manifest embedded in metadata) and serve it.

    The gguf is the drop-in 'model': unzip into a models directory and point
    merino serve at the file — tokenizer/router/experts config travels inside.
    """
    import gguf as gguf_mod
    m = gguf_mod.manifest_from_gguf(gguf_path)
    return _engine_from_manifest(m)


# ---------------- HTTP surface (OpenAI-compatible) ----------------
class _Handler(BaseHTTPRequestHandler):
    engine = None            # set on the server class
    model_name = DEFAULT_MODEL_NAME
    protocol_version = "HTTP/1.1"   # keep-alive: reuse the TCP connection

    def log_message(self, fmt, *a):
        if getattr(self.server, "verbose", False):
            sys.stderr.write("merino %s - %s\n" % (self.address_string(), fmt % a))

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client hung up mid-response; nothing to do

    def do_GET(self):
        if self.path in ("/v1/models", "/models"):
            self._send(200, {"object": "list",
                             "data": [{"id": self.model_name,
                                       "object": "model",
                                       "created": 0,
                                       "owned_by": "merino"}]})
        elif self.path == "/health":
            self._send(200, {"status": "ok", "model": self.model_name})
        elif self.path == "/metrics":
            info = dict(self.server.engine.metrics()) if self.server.engine else {}
            info["model"] = self.model_name
            self._send(200, info)
        else:
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            req = None
        if self.path == "/v1/feedback":
            self._feedback(req)
            return
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})
            return
        if req is None:
            self._send(400, {"error": {"message": "invalid JSON body"}})
            return
        query = self._extract_query(req)
        if not query:
            self._send(400, {"error": {"message": "no user message found"}})
            return
        # session identity: explicit field/header, else the `user` field, else
        # stateless single-shot (old behavior)
        session = (req.get("session")
                   or self.headers.get("X-Merino-Session")
                   or req.get("user"))
        if not self.server.engine.acquire_slot():
            self._send(503, {"error": {"message": "server busy (max_inflight reached)"}})
            return
        try:
            if session:
                result = self.server.engine.answer_turn(str(session), query)
            else:
                result = self.server.engine.answer(query)
        except Exception as exc:  # never crash the server on one bad query
            self._send(500, {"error": {"message": f"inference failed: {exc}"}})
            return
        finally:
            self.server.engine.release_slot()
        answer = result["answer"]
        # extra routing info rides along in a merino extension field
        merino_info = {"activated_experts": result["activated_experts"],
                       "expert_answers": result["expert_answers"],
                       "cached": result.get("cached", False)}
        if result.get("failed_experts"):
            merino_info["failed_experts"] = result["failed_experts"]
        if "turn_id" in result:
            merino_info.update({
                "turn_id": result["turn_id"],
                "turn_switched": result["turn_switched"],
                "turn_reason": result["turn_reason"],
                "preloaded_next": result["preloaded_next"]})
        self._send(200, {
            "id": "chatcmpl-merino",
            "object": "chat.completion",
            "model": self.model_name,
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": answer},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                      "total_tokens": 0},
            "merino": merino_info})

    def _feedback(self, req):
        """POST /v1/feedback: runtime quality signal for one expert."""
        if not isinstance(req, dict):
            self._send(400, {"error": {"message": "invalid JSON body"}})
            return
        expert, score = req.get("expert"), req.get("score")
        if not isinstance(expert, str) or not expert:
            self._send(400, {"error": {"message": "expert (str) required"}})
            return
        if not isinstance(score, (int, float)) or not 0.0 <= float(score) <= 1.0:
            self._send(400, {"error": {"message": "score must be a number 0..1"}})
            return
        entry = self.server.engine.feedback(
            expert, float(score), req.get("note", ""),
            req.get("session", ""), req.get("turn_id"))
        self._send(200, {"status": "recorded", "entry": entry})

    @staticmethod
    def _extract_query(req):
        msgs = req.get("messages")
        if msgs:
            for m in reversed(msgs):
                if m.get("role") == "user":
                    c = m.get("content", "")
                    if isinstance(c, list):  # multimodal-ish content blocks
                        c = " ".join(p.get("text", "") for p in c
                                     if isinstance(p, dict))
                    return str(c).strip()
        if req.get("prompt"):
            return str(req["prompt"]).strip()
        return ""


def serve(host="0.0.0.0", port=DEFAULT_PORT, engine=None, model_name=DEFAULT_MODEL_NAME,
          verbose=False):
    try:
        server = ThreadingHTTPServer((host, port), _Handler)
    except OSError as exc:
        print(f"merino: cannot bind {host}:{port} ({exc}). "
              "Is something else already on that port? Pass --port <other>.",
              file=sys.stderr)
        raise SystemExit(1)
    server.engine = engine
    server.model_name = model_name
    server.verbose = verbose
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)  # client disconnects != crash
    print(f"merino v{MERINO_VERSION} serving '{model_name}' on http://{host}:{port}")
    print(f"  OpenAI-compatible: /v1/chat/completions, /v1/completions, /v1/models")
    print(f"  health:            /health")
    print(f"  metrics:           /metrics    feedback: POST /v1/feedback")

    def _on_signal(signum, _frame):
        # graceful: stop accepting, let in-flight requests finish, then exit
        print(f"\nmerino: signal {signum} -> draining")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def build_parser():
    import argparse
    p = argparse.ArgumentParser(
        description="merino serve: run the tokenizer+router+experts stack as one model")
    p.add_argument("--model-dir", help="exported virtual-model folder "
                   "(merino_manifest.json) or merino tunnel .gguf; "
                   "overrides the flags below")
    p.add_argument("--registry", default="merino_experts.json")
    p.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--router-dir", default=None)
    p.add_argument("--quant", default="int4", choices=["int4", "int8", "bf16"])
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    p.add_argument("--fake", action="store_true",
                   help="deterministic stub answers; no GPU/weights needed")
    p.add_argument("--cache-size", type=int, default=DEFAULT_CACHE_SIZE,
                   help=f"bounded LRU answer cache entries (default {DEFAULT_CACHE_SIZE})")
    p.add_argument("--no-cache", action="store_true",
                   help="disable the answer cache")
    p.add_argument("--parallel", type=int, default=DEFAULT_PARALLEL,
                   help=f"expert inference threads (default {DEFAULT_PARALLEL})")
    p.add_argument("--max-inflight", type=int, default=DEFAULT_MAX_INFLIGHT,
                   help=f"in-flight requests before 503 busy (default "
                        f"{DEFAULT_MAX_INFLIGHT})")
    p.add_argument("--max-experts", type=int, default=None,
                   help="cap experts activated per query (0 = uncapped; "
                        "falls back to merino_config.json 'max_experts')")
    p.add_argument("--verbose", action="store_true",
                   help="log every request to stderr")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    # saved config (merino config menu) supplies defaults for the serving knobs
    try:
        import ux
        cfg = ux.load_config()
    except Exception:
        cfg = {}
    cfg_router = args.router_dir or cfg.get("router_dir") or None
    cfg_max_experts = (args.max_experts if args.max_experts is not None
                       else int(cfg.get("max_experts") or 0) or None)
    if args.model_dir:
        if args.model_dir.endswith(".gguf"):
            engine = build_engine_from_gguf(args.model_dir)
        else:
            engine = build_engine_from_manifest(args.model_dir)
        if args.fake:
            engine.fake = True
        if cfg_max_experts is not None:
            engine.max_experts = cfg_max_experts
        engine.load()
    else:
        engine = MerinoEngine(args.registry, args.base_model, args.runs_dir,
                              router_dir=cfg_router, quant=args.quant,
                              fake=args.fake,
                              cache_size=0 if args.no_cache else args.cache_size,
                              parallel=args.parallel,
                              max_inflight=args.max_inflight,
                              max_experts=cfg_max_experts).load()
    serve(args.host, args.port, engine, args.model_name, verbose=args.verbose)
