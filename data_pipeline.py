# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""Data pipeline: scrape web material -> teacher Q&A batches -> verify ->
verified dataset JSONL. A few dozen questions per batch; continue or stop per
batch; every pair needs multiple corroborating sources before it is kept.
"""
import hashlib
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field

from teacher_client import TeacherClient, QAPair

BATCH_SIZE_DEFAULT = 32  # "a few dozen questions every time"
MIN_SOURCES = 2          # verify answer & find multiple sources
SCRAPE_TIMEOUT = 20


def _ua_headers():
    return {"User-Agent": "Mozilla/5.0 (compatible; MerinoTrainer/1.0)"}


def fetch_text(url: str) -> str:
    """Fetch a URL and reduce it to plain text (bs4 if available, else regex)."""
    req = urllib.request.Request(url, headers=_ua_headers())
    with urllib.request.urlopen(req, timeout=SCRAPE_TIMEOUT) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
    except ImportError:
        text = re.sub(r"<[^>]+>", " ", raw)
        text = re.sub(r"\s+", " ", text)
    return text


def chunk_text(text: str, max_chars=1500, overlap=200):
    chunks, start = [], 0
    while start < len(text) and len(chunks) < 20:
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end].strip())
        start = end - overlap if end < len(text) else len(text)
    return [c for c in chunks if len(c) > 200]


class DedupStore:
    """Persistent hash set so the same question is never trained twice."""

    def __init__(self, path):
        self.path = path
        self.seen = set()
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                self.seen = set(json.load(fh))

    @staticmethod
    def norm(q: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()

    def is_dup(self, question: str) -> bool:
        return self.norm(question) in self.seen

    def add(self, question: str):
        self.seen.add(self.norm(question))

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(sorted(self.seen), fh)
        os.replace(tmp, self.path)


@dataclass
class BatchReport:
    round: int = 0
    generated: int = 0
    accepted: int = 0
    rejected: int = 0
    duplicates: int = 0
    sources_per_pair: dict = field(default_factory=dict)


class DataPipeline:
    def __init__(self, teacher: TeacherClient, out_dir: str,
                 batch_size=BATCH_SIZE_DEFAULT, min_sources=MIN_SOURCES):
        self.teacher = teacher
        self.out_dir = out_dir
        self.batch_size = batch_size
        self.min_sources = min_sources
        os.makedirs(out_dir, exist_ok=True)
        self.dedup = DedupStore(os.path.join(out_dir, "seen_questions.json"))

    # ---------------- sources ----------------
    def gather_sources(self, expert, seeds: list) -> list:
        """Scrape seed URLs; return text chunks usable as QA ground material."""
        snippets = []
        for url in seeds:
            try:
                snippets.extend(chunk_text(fetch_text(url)))
            except Exception as exc:
                print(f"  [skip] {url}: {exc}")
        return snippets

    def find_corroborating_sources(self, pair: QAPair, expert) -> list:
        """Find independent sources supporting the answer (teacher-assisted).

        Uses the teacher to name concrete, checkable source URLs, then
        actually fetches them and checks key-token overlap. Returns only
        sources whose text genuinely mentions the answer content.
        """
        prompt = {
            "task": "source_finding",
            "model_name": self.teacher.model,
            "question": pair.question,
            "answer": pair.answer,
            "rules": [
                f"Give {self.min_sources + 2} independent URLs (docs, reference "
                "sites, textbooks) whose content would support this answer.",
                "Answer {\"urls\": [...]} as JSON only.",
            ],
        }
        text = self.teacher._post("/chat/completions", {
            "model": self.teacher.model,
            "messages": [{"role": "system",
                          "content": "You never invent URLs. JSON only."},
                         {"role": "user", "content": json.dumps(prompt)}],
            "max_tokens": 512, "temperature": 0.0, "stream": False,
        }, timeout=120)["choices"][0]["message"]["content"]
        try:
            urls = json.loads(text[text.find("{"):text.rfind("}") + 1]).get("urls", [])
        except (json.JSONDecodeError, ValueError):
            return []

        # Answer "content tokens" that a corroborating page should mention.
        key_tokens = {t for t in re.findall(r"[A-Za-z0-9]{4,}", pair.answer.lower())}
        verified_sources = []
        for url in urls[:6]:
            try:
                page = fetch_text(url).lower()
            except Exception:
                continue
            hits = sum(1 for t in key_tokens if t in page)
            if key_tokens and hits / len(key_tokens) >= 0.3:
                verified_sources.append(url)
            if len(verified_sources) >= self.min_sources:
                break
        return verified_sources

    # ---------------- one expert's data round ----------------
    def collect_for_expert(self, expert, seeds: list, max_rounds=3,
                           target_pairs=None) -> list:
        """Scrape a few dozen Qs per round; teacher verifies and calls it.

        Returns verified QAPair list (multi-source corroborated).
        """
        target_pairs = target_pairs or self.batch_size
        snippets = self.gather_sources(expert, seeds)
        if not snippets:
            raise RuntimeError(f"no scrapable material for {expert.id}")

        accepted, round_no = [], 0
        report_total = BatchReport()
        while round_no < max_rounds:
            round_no += 1
            print(f"[{expert.id}] round {round_no}: generating ~{target_pairs} Q&A pairs")
            pairs = self.teacher.generate_qa_batch(expert, snippets,
                                                   n_pairs=target_pairs)
            report = BatchReport(round=round_no)
            report.generated = len(pairs)

            for pair in pairs:
                if self.dedup.is_dup(pair.question):
                    report.duplicates += 1
                    continue
                verdict = self.teacher.verify_answer(expert, pair)
                if not verdict["correct"] or verdict["confidence"] < 0.6:
                    report.rejected += 1
                    continue
                sources = self.find_corroborating_sources(pair, expert)
                if len(sources) < self.min_sources:
                    report.rejected += 1
                    continue
                pair.verified = True
                pair.sources = sources
                accepted.append(pair)
                self.dedup.add(pair.question)

            report.accepted = len(pairs) - report.rejected - report.duplicates
            report_total.generated += report.generated
            report_total.accepted += report.accepted
            report_total.rejected += report.rejected
            report_total.duplicates += report.duplicates
            report_total.sources_per_pair.update(report.sources_per_pair)
            print(f"  accepted={report.accepted} rejected={report.rejected} "
                  f"duplicates={report.duplicates}")

            # teacher monitoring + stop call (teacher knows its own model name)
            stats = {
                "expert_id": expert.id,
                "round": round_no,
                "accepted_total": len(accepted),
                "target_pairs": target_pairs,
                "last_round": vars(report),
            }
            try:
                health = self.teacher.monitor(stats)
                if health.get("health") == "broken":
                    print(f"  teacher reports degraded pipeline: {health.get('notes')}")
            except Exception as exc:
                print(f"  monitor call failed: {exc}")

            decision = self.teacher.should_continue(
                expert, round_no, max_rounds, len(accepted), report.rejected)
            print(f"  teacher decision: continue={decision['continue']} "
                  f"({decision.get('reason', '')})")
            if not decision["continue"]:
                break

        self.dedup.save()
        return accepted

    def write_dataset(self, expert, pairs: list) -> str:
        path = os.path.join(self.out_dir, f"{expert.slug}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for p in pairs:
                fh.write(json.dumps({
                    "question": p.question,
                    "answer": p.answer,
                    "sources": p.sources,
                    "expert_id": expert.id,
                }, ensure_ascii=False) + "\n")
        return path


if __name__ == "__main__":
    # smoke test without a server: verify chunking + dedup logic
    text = "word " * 2000
    chunks = chunk_text(text)
    assert len(chunks) >= 1 and len(chunks[0]) <= 1700
    store = DedupStore("/tmp/_dedup_test.json")
    store.add("What is 2+2?")
    assert store.is_dup("What is   2+2?")
    assert not store.is_dup("What is 3+3?")
    print("data_pipeline self-test OK")
