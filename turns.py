# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""Turn-aware routing: when does a new turn start, and what gets prepped early?

The router must NOT re-route on every message. A *turn* is one task or topic:

  - follow-ups inside a turn keep the already-active expert set;
  - a message that starts a new turn re-routes the router;
  - while the current turn is still live, the NEXT turn's expert set is
    computed speculatively and its adapters warmed in the background, so the
    switch is fast when the boundary actually fires.

Boundary detection is heuristic by default (fast, no extra GPU call) and can
be upgraded to a router-assisted decision by the caller. Speculation runs on
a background thread so it never blocks a reply; in --fake mode it runs
synchronously so demos and tests stay deterministic.
"""
import re
import threading

TOKEN_RE = re.compile(r"[a-z0-9']+")

SWITCH_MARKERS = ("new question", "different topic", "change of topic",
                  "next topic", "move on to", "new task", "another question",
                  "let's talk about", "switch to", "on to the next")

FOLLOWUPS = {"yes", "no", "ok", "okay", "sure", "do it", "go on", "continue",
             "more", "explain", "why", "how", "thanks", "thank you", "and",
             "and then", "please", "got it", "cool", "nice", "right", "same",
             "follow up", "follow-up", "go deeper", "deeper", "more detail",
             "elaborate", "any more", "carry on", "keep going"}

# messages starting with one of these are elaborating the current turn
CONT_PREFIXES = ("and ", "also ", "plus ", "what about ", "how about ",
                 "ok and ", "okay and ", "and then ", "one more ")

# function words / acknowledgements: not evidence of a topic on their own
STOPWORDS = {"a", "an", "the", "and", "or", "but", "of", "to", "in", "on",
             "at", "for", "with", "is", "are", "was", "were", "be", "it",
             "this", "that", "these", "those", "my", "your", "their", "our",
             "i", "you", "he", "she", "we", "they", "do", "does", "did",
             "can", "could", "will", "would", "should", "may", "might",
             "not", "no", "yes", "ok", "okay", "thanks", "thank", "please",
             "more", "explain", "why", "how", "what", "when", "where", "who",
             "which", "go", "continue", "then", "same", "right", "cool",
             "nice", "got", "sure", "yeah", "yep", "nah", "now", "just",
             "about", "from", "up", "down", "out", "off", "again", "too"}


def _tokens(text):
    return set(TOKEN_RE.findall(text.lower()))


def is_new_turn(history, query):
    """Heuristic turn-boundary decision -> (is_new, reason).

    history: earlier user queries in this session (may be empty).

    Order of evidence:
      1. explicit follow-up phrases / acknowledgement-only messages -> stay
      2. continuation prefixes ("and ...", "also ...") -> stay
      3. explicit topic-switch markers -> new
      4. shared CONTENT vocabulary with recent context -> stay
      5. short/no-signal messages -> stay (cheap to stay; a wrong switch is
         more disruptive than a stale expert for one message)
      6. otherwise: topic shift -> new
    """
    toks = _tokens(query)
    if not history:
        return True, "first message"
    q = query.strip().lower().rstrip("?!.,;:").strip()
    if q in FOLLOWUPS:
        return False, "acknowledgement / follow-up phrase"
    if any(q.startswith(p) for p in CONT_PREFIXES):
        return False, "continuation prefix"
    content = {t for t in toks if t not in STOPWORDS}
    if not content:
        return False, "acknowledgement words only"
    if any(m in q for m in SWITCH_MARKERS):
        return True, "explicit topic switch"
    recent = {t for t in _tokens(" ".join(history[-2:])) if t not in STOPWORDS}
    strong_overlap = {t for t in (content & recent) if len(t) >= 3}
    if strong_overlap:
        return False, "shared vocabulary"
    if len(content) <= 1:
        return False, "weak signal (staying in turn)"
    return True, "topic shift (no strong overlap)"


class TurnState:
    """Per-session routing state."""

    def __init__(self):
        self.turn_id = 0
        self.active = None        # expert IDs active this turn (None = unrouted)
        self.queries = []         # user queries so far, this session
        self.pending = []         # speculatively prepared next-turn experts
        self.pending_ready = False
        self.last_reason = "first message"
        self.switched = False     # did THIS message start a new turn?


class TurnManager:
    """Decides turn boundaries and preps the next expert set ahead of time.

    route_fn(query) -> expert IDs (the engine's router, retained-filtered).
    warm_fn(ids)    -> pre-loads those adapters (no-op in fake mode).
    """

    def __init__(self, route_fn, warm_fn=None, fake=False, boundary_fn=None):
        self.route_fn = route_fn
        self.warm_fn = warm_fn or (lambda ids: None)
        # optional router-assisted boundary: boundary_fn(history, query) ->
        # True (new turn) / False (continue) / None (fall back to heuristics).
        # Lets a trained router replace the hand-written heuristics later.
        self.boundary_fn = boundary_fn
        self.fake = fake
        self.sessions = {}
        self._lock = threading.Lock()

    def get(self, session_id):
        with self._lock:
            if session_id not in self.sessions:
                self.sessions[session_id] = TurnState()
            return self.sessions[session_id]

    def process(self, session_id, query):
        """Advance the session's turn for `query`; returns its TurnState.

        Does not route or answer: the caller routes state.active when it is
        still None, then answers with the active set.
        """
        state = self.get(session_id)
        state.queries.append(query)
        if state.active is None:
            # first routed message of the session -> turn 0
            state.switched = True
            state.turn_id = 0
            state.last_reason = "first message"
            return state
        verdict = None
        if self.boundary_fn is not None:
            try:
                verdict = self.boundary_fn(state.queries[:-1], query)
            except Exception:
                verdict = None   # a broken boundary head must not break serving
        if verdict is not None:
            is_new, reason = bool(verdict), "router-assisted boundary"
        else:
            is_new, reason = is_new_turn(state.queries[:-1], query)
        state.switched = is_new
        state.last_reason = reason
        if is_new:
            state.turn_id += 1
            state.active = None      # caller will re-route
            state.pending = []
            state.pending_ready = False
        return state

    def speculate(self, state):
        """Prepare the next turn's expert set (background unless fake).

        Routes the recent conversation as 'where is this discussion heading'
        and warms those adapters, so when the boundary fires the switch is
        already paid for.
        """
        context = " ".join(state.queries[-3:])

        def work():
            try:
                ids = self.route_fn(context)
            except Exception:
                return
            if not ids:
                return
            state.pending = ids
            try:
                self.warm_fn(ids)
            except Exception:
                pass
            state.pending_ready = True

        if self.fake:
            work()          # deterministic + synchronous in fake/demo mode
            return
        threading.Thread(target=work, daemon=True).start()