# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""Client for the local teacher model (unsloth serving OpenAI-compatible API).

Default endpoint is http://localhost:8888/v1 with the Qwen 4 35B A3B expert.
The teacher is told its own model name so it can self-monitor and call when to
end each data-generation round (per the project design).
"""
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 8888
DEFAULT_TEACHER_MODEL = "Qwen/Qwen4-35B-A3B"  # unsloth's Qwen 4 35B A3B
DEFAULT_MAX_TOKENS = 2048

SYSTEM_TEACHER = (
    "You are the data-generation teacher for training small specialist language "
    "experts. You are told your own model name so you can self-monitor and "
    "decide when to end a round. You produce ONLY direct question/answer pairs "
    "for reinforcement learning: no chain-of-thought, no reasoning traces, no "
    "explanations of your process. Answers must be short, factual, and "
    "verifiable against sources. You must always reply with a single valid JSON "
    "object and nothing else."
)


class TeacherError(Exception):
    pass


@dataclass
class QAPair:
    question: str
    answer: str
    sources: list = field(default_factory=list)
    verified: bool = False


def _extract_json(text: str):
    """Pull the first JSON object out of a model response (tolerant of fences)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise TeacherError(f"no JSON object in response: {text[:200]!r}")
    return json.loads(text[start:end + 1])


class TeacherClient:
    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT,
                 model=DEFAULT_TEACHER_MODEL, max_tokens=DEFAULT_MAX_TOKENS,
                 temperature=0.2):
        self.base_url = f"http://{host}:{port}/v1"
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    # ---------------- low level ----------------
    def _post(self, path: str, payload: dict, timeout: int = 300, retries: int = 2):
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last = None
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                # 5xx from the local provider is a hiccup worth retrying;
                # 4xx means our request is wrong — fail fast
                if exc.code >= 500 and attempt < retries:
                    last = exc
                else:
                    raise TeacherError(f"teacher HTTP {exc.code}: {exc.read()[:300]!r}")
            except (urllib.error.URLError, OSError) as exc:
                if attempt < retries:
                    last = exc
                else:
                    raise TeacherError(
                        f"cannot reach teacher at {self.base_url} ({last or exc}). "
                        "Is unsloth serving there? e.g. `unsloth serve --port ...`")
            time.sleep(min(2 ** attempt, 8))   # 1s, 2s backoff

    def chat(self, messages, timeout=300) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }
        data = self._post("/chat/completions", payload, timeout=timeout)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise TeacherError(f"malformed teacher response: {data!r}"[:400])

    def list_models(self) -> list:
        """Ask the provider which models it serves (for the launcher menu)."""
        try:
            req = urllib.request.Request(self.base_url + "/models")
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return [m["id"] for m in data.get("data", [])]
        except Exception:
            return []

    # ---------------- teacher tasks ----------------
    def generate_qa_batch(self, expert, scraped_snippets, n_pairs=24,
                          extra_constraints="") -> list:
        """Teacher reads scraped web material and emits n_pairs Q&A JSON pairs."""
        prompt = {
            "task": "question_answer_generation",
            "model_name": self.model,
            "expert": {
                "id": expert.id, "name": expert.name, "area": expert.area,
                "level": expert.training_priority,
                "responsibility": expert.responsibility,
                "training_objective": expert.training_objective,
            },
            "target_pairs": n_pairs,
            "rules": [
                "Each pair: {\"question\": ..., \"answer\": ...}",
                "Answers are direct and factual; NO reasoning/CoT anywhere.",
                "Questions must target the expert's responsibility, not general chat.",
                "Every answer must be checkable against the provided snippets.",
            ],
            "scraped_material": scraped_snippets[:20],
            "extra_constraints": extra_constraints,
        }
        data = self._post("/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_TEACHER},
                         {"role": "user", "content": json.dumps(prompt)}],
            "max_tokens": 4096, "temperature": 0.4, "stream": False,
        })
        text = data["choices"][0]["message"]["content"]
        obj = _extract_json(text)
        pairs = obj.get("pairs") or obj.get("qas") or []
        out = []
        for p in pairs:
            q, a = str(p.get("question", "")).strip(), str(p.get("answer", "")).strip()
            if q and a:
                out.append(QAPair(question=q, answer=a))
        if not out:
            raise TeacherError("teacher returned no usable QA pairs")
        return out

    def verify_answer(self, expert, pair) -> dict:
        """Second, independent pass: is the answer legit? Returns verdict JSON."""
        prompt = {
            "task": "answer_verification",
            "model_name": self.model,
            "expert_id": expert.id,
            "question": pair.question,
            "proposed_answer": pair.answer,
            "rules": [
                "Answer {\"correct\": true/false, \"corrected_answer\": ..., "
                "\"confidence\": 0.0-1.0}",
                "Be strict: reject answers that are plausible but unsupported.",
                "No reasoning text, JSON only.",
            ],
        }
        data = self._post("/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_TEACHER},
                         {"role": "user", "content": json.dumps(prompt)}],
            "max_tokens": 512, "temperature": 0.0, "stream": False,
        })
        verdict = _extract_json(data["choices"][0]["message"]["content"])
        verdict["correct"] = bool(verdict.get("correct"))
        verdict["confidence"] = float(verdict.get("confidence", 0.5))
        if not verdict["correct"] and verdict.get("corrected_answer"):
            pair.answer = str(verdict["corrected_answer"]).strip()
        return verdict

    def monitor(self, stats: dict) -> dict:
        """Teacher reviews run statistics and reports quality."""
        prompt = {
            "task": "monitor",
            "model_name": self.model,
            "stats": stats,
            "rules": [
                "Answer {\"health\": \"good|degraded|broken\", "
                "\"notes\": ..., \"continue\": true/false}",
                "JSON only, no reasoning.",
            ],
        }
        data = self._post("/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_TEACHER},
                         {"role": "user", "content": json.dumps(prompt)}],
            "max_tokens": 512, "temperature": 0.1, "stream": False,
        })
        return _extract_json(data["choices"][0]["message"]["content"])

    def should_continue(self, expert, round_no: int, max_rounds: int,
                        accepted: int, rejected: int) -> dict:
        """Teacher (knowing its own model name) calls when the round ends."""
        prompt = {
            "task": "round_control",
            "model_name": self.model,  # <- teacher is told its own name here
            "expert_id": expert.id,
            "round": round_no,
            "max_rounds": max_rounds,
            "accepted_pairs": accepted,
            "rejected_pairs": rejected,
            "rules": [
                "Answer {\"continue\": true/false, \"reason\": ...}",
                "End the round when pairs are redundant, quality is low, "
                "or the expert's objective is sufficiently covered.",
                "JSON only.",
            ],
        }
        data = self._post("/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_TEACHER},
                         {"role": "user", "content": json.dumps(prompt)}],
            "max_tokens": 256, "temperature": 0.1, "stream": False,
        })
        decision = _extract_json(data["choices"][0]["message"]["content"])
        decision["continue"] = bool(decision.get("continue", False))
        return decision

    # ---------------- router tasks ----------------
    def generate_routing_assignments(self, catalog, snippets, n_assignments=24,
                                     extra_constraints="") -> list:
        """Teacher proposes routing assignments: query -> expert IDs + reference
        answer. The teacher is told its own model name (same self-monitoring
        contract as expert data generation).
        """
        prompt = {
            "task": "routing_assignment",
            "model_name": self.model,
            "expert_catalog": catalog,
            "target_assignments": n_assignments,
            "rules": [
                "Answer {\"assignments\": [{\"query\": ..., \"experts\": [ids], "
                "\"reference_answer\": ..., \"rationale\": ...}]}",
                "Experts must be IDs copied exactly from the catalog; pick 1-4 "
                "per query.",
                "Reference answers are short, factual and verifiable; "
                "NO reasoning/CoT anywhere, including the rationale.",
                "Queries must be realistic user questions that genuinely need "
                "the chosen experts.",
            ],
            "scraped_material": snippets[:20],
            "extra_constraints": extra_constraints,
        }
        data = self._post("/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_TEACHER},
                         {"role": "user", "content": json.dumps(prompt)}],
            "max_tokens": 4096, "temperature": 0.4, "stream": False,
        })
        obj = _extract_json(data["choices"][0]["message"]["content"])
        assignments = obj.get("assignments")
        if not isinstance(assignments, list) or not assignments:
            raise TeacherError("teacher returned no routing assignments")
        return assignments

    def verify_routing(self, query, proposed_experts, reference_answer) -> dict:
        """Independent second pass on a routing assignment."""
        prompt = {
            "task": "routing_verification",
            "model_name": self.model,
            "query": query,
            "proposed_experts": proposed_experts,
            "reference_answer": reference_answer,
            "rules": [
                "Answer {\"correct\": true/false, \"experts\": [...], "
                "\"reference_answer\": ..., \"confidence\": 0.0-1.0}",
                "Reject assignments where the chosen experts could not plausibly "
                "produce a correct reference answer, or the reference answer is "
                "wrong/unsupported. May replace experts or the answer.",
                "JSON only, no reasoning text.",
            ],
        }
        data = self._post("/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_TEACHER},
                         {"role": "user", "content": json.dumps(prompt)}],
            "max_tokens": 512, "temperature": 0.0, "stream": False,
        })
        verdict = _extract_json(data["choices"][0]["message"]["content"])
        verdict["correct"] = bool(verdict.get("correct"))
        verdict["confidence"] = float(verdict.get("confidence", 0.5))
        verdict["reference_answer"] = str(
            verdict.get("reference_answer") or reference_answer).strip()
        experts = verdict.get("experts")
        verdict["experts"] = ([str(x) for x in experts]
                              if isinstance(experts, list) else proposed_experts)
        return verdict

    def should_continue_round(self, label, round_no, max_rounds, accepted,
                              rejected) -> dict:
        """Generic round stop-call (same contract as should_continue, but for
        any data stream, e.g. routing assignments). Teacher knows its own name.
        """
        prompt = {
            "task": "round_control",
            "model_name": self.model,
            "stream": label,
            "round": round_no,
            "max_rounds": max_rounds,
            "accepted_items": accepted,
            "rejected_items": rejected,
            "rules": [
                "Answer {\"continue\": true/false, \"reason\": ...}",
                "End the round when items are redundant, quality is low, or the "
                "stream is sufficiently covered.",
                "JSON only.",
            ],
        }
        data = self._post("/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_TEACHER},
                         {"role": "user", "content": json.dumps(prompt)}],
            "max_tokens": 256, "temperature": 0.1, "stream": False,
        })
        decision = _extract_json(data["choices"][0]["message"]["content"])
        decision["continue"] = bool(decision.get("continue", False))
        return decision
