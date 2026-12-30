# Merino

**500-expert Mixture-of-Experts, trained entirely by RL, served as ONE model.**

Merino trains the 500 specialists proposed in `merino_experts.json` as
independently-trained experts, trains a router that decides which experts a
question needs per *turn*, and serves the whole stack — tokenizer → router →
activated experts → composer — behind an OpenAI-compatible HTTP API, so any
tool that speaks OpenAI can talk to it as a single model.

- **License:** [AGPL-3.0-or-later](LICENSE)
- **Version:** 1.1.0 (`merino -v`)
- **Python:** 3.10+ (3.9 and older will not run)

---

## Table of contents

1. [What Merino is](#what-merino-is)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Quick start](#quick-start)
5. [Command reference](#command-reference)
6. [Serving (`merino serve`)](#serving-merino-serve)
7. [Training the experts](#training-the-experts)
8. [Training the router & tuning](#training-the-router--tuning)
9. [Exporting a virtual model](#exporting-a-virtual-model)
10. [Turn-aware routing](#turn-aware-routing)
11. [Serving architecture](#serving-architecture)
12. [Configuration](#configuration)
13. [`merino doctor`](#merino-doctor)
14. [Troubleshooting](#troubleshooting)
15. [Project layout](#project-layout)
16. [License](#license)

---

## What Merino is

Three trained components, one serving surface:

| Component | What it is | How it's trained |
|---|---|---|
| **Experts** (500) | LoRA adapters on the base model, one per registry entry | RL (GRPO) on verified Q&A pairs only — no reasoning data |
| **Router** | Picks the expert set for each turn | RL where reward = routing-set accuracy |
| **Student** | Final answerer that sees the router's activated experts | Joint RL over all merged gold data (`train-tune`) |

A **teacher model** (default: Qwen 4 35B A3B, served locally by unsloth)
generates and verifies all training data. Every Q&A pair must be corroborated
by at least 2 actually-fetched sources before it trains anything — the
pipeline is built to refuse hallucinated data.

Data collection is entirely RL-oriented: questions and answers, no chain of
thought. The reward is 1.0 for an exact/normalized (or numerically tolerant)
match, 0.0 otherwise, with a penalty for completions that sprawl like
reasoning.

## Requirements

**To serve / use the CLI:** Python 3.10+. Nothing else.

**To train (the heavy part):**

```bash
pip install -r requirements.txt   # torch, transformers, peft, trl, datasets, ...
```

plus a teacher server. The standard setup is unsloth on localhost:

```bash
unsloth serve <your-qwen-4-35b-a3b-gguf> --port 8888
```

Quantization honesty: weights cannot be *updated* while frozen in INT4.
`--quant int4` (default) means QLoRA — 4-bit NF4 frozen base + LoRA adapters,
the standard fully-4-bit approach. `bitsandbytes` 4-bit works on Linux CUDA;
on macOS use `--quant bf16` (MPS).

## Installation

Unzip the release anywhere:

```bash
unzip merino-cli.zip
cd cli
```

### macOS / Linux — make `merino` work from any directory

```bash
./install.sh
```

This symlinks the `merino` shim into `~/.local/bin` (or `$MERINO_BIN`),
copies the CLI to `~/.local/share/merino`, and adds one PATH line to your
shell rc if needed. Then open a new terminal (or `source` your rc):

```bash
merino -h
```

If your unpacker dropped the exec bit: `sh install.sh`.

Prefer no PATH changes at all? Run it in place:

```bash
./merino -h          # or: python3 merino.py -h
```

### Windows

No installer needed — run `merino.bat` from the `cli` folder (Python 3.10+
on PATH), or add the folder to PATH yourself:

```bat
merino.bat -h
```

### As a Python package

```bash
pip install -e .      # gives you the same global `merino`
```

## Quick start

```bash
merino -v                    # merino 1.1.0
merino doctor --fix          # self-heal configs, registry, runs/ tree
merino status                # dashboard: what's trained, retained, failed

# no GPU / no teacher? deterministic fake server to try the API:
merino serve --fake --port 8899

# real serving (needs a trained runs/ tree):
merino serve --port 8899

# the full training flow (interactive menus):
merino train
```

## Command reference

| Command | What it does |
|---|---|
| `merino train` | Full expert pipeline: scrape → Q&A → verify → RL train → eval gate (interactive menus + saved config) |
| `merino train-router` | Full router training run: assignments → verify → empirical check → GRPO → gate |
| `merino train-tune` | Joint RL of router + student on all merged gold data |
| `merino route --query "..."` | One-shot runtime routing demo |
| `merino ask` | Interactive, turn-aware Q&A session through the trained router |
| `merino serve [...]` | OpenAI-compatible server: tokenizer + router + experts as one model |
| `merino export [...]` | Write a drop-in virtual-model folder |
| `merino gguf [...]` | Package the stack as a GGUF tunnel `.gguf` + drop-in zip (LM Studio ready) |
| `merino status [--verbose]` | Dashboard over `runs/`: retained/dropped experts, router + tune state |
| `merino config` | Interactive menu: train config (quant / RL rewards / experts), import expert, swap router, max experts |
| `merino config --show / --reset` | Show / reset saved `merino_config.json` |
| `merino doctor [--fix]` | Diagnose & repair configs, registry, runs/ tree, runtime feedback |
| `merino -v` / `--version` | Print version |

Every subcommand takes `-h` for its own full help: `merino serve -h`,
`merino train -h`, etc.

## Serving (`merino serve`)

```bash
merino serve --port 8899                 # from a trained runs/ tree
merino serve --fake --port 8899          # no GPU: deterministic stub answers
merino serve --model-dir merino-moe      # from an exported virtual-model folder
merino serve --model-dir merino-moe.gguf # from a GGUF tunnel model
```

### Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/chat/completions` | POST | OpenAI chat API (the main one) |
| `/v1/completions` | POST | OpenAI completions API |
| `/v1/models` | GET | Lists the served model |
| `/health` | GET | Liveness |
| `/metrics` | GET | Counters, cache stats, per-expert latency, in-flight, uptime |
| `/v1/feedback` | POST | Runtime quality signal per expert (see below) |

### Example

```bash
curl http://localhost:8899/v1/chat/completions -d '{
  "model": "merino-moe",
  "messages": [{"role": "user", "content": "solve x^2=4"}]}'
```

The response includes a `merino` extension field showing which experts were
activated, their individual answers, and turn state (`turn_id`,
`turn_switched`, `turn_reason`, `preloaded_next`) — useful for debugging
routing.

### Sessions & turns

Send a `session` field, an `X-Merino-Session` header, or the OpenAI `user`
field to get turn-aware routing: follow-up messages keep the expert set,
topic shifts start a new turn, and the next turn's experts are pre-warmed in
the background (see [Turn-aware routing](#turn-aware-routing)). No session =
stateless single-shot.

### Runtime feedback loop

```bash
curl http://localhost:8899/v1/feedback -d '{
  "expert": "MATH-L4-06", "score": 0.9, "note": "correct, well structured"}'
```

Scores (0..1) append to `runs/_feedback.jsonl`. `merino doctor` flags experts
averaging < 0.5 over 3+ ratings, and `merino status` shows them — so runtime
quality feeds the next retention pass.

### Serve flags

| Flag | Default | Meaning |
|---|---|---|
| `--host` / `--port` | `0.0.0.0` / `8899` | Bind address (teacher lives on 8888; keep serving separate) |
| `--model-name` | `merino-moe` | Model id reported by the API |
| `--registry` | `merino_experts.json` | Expert registry path |
| `--base-model` | `Qwen/Qwen4-35B-A3B` | Base model for adapters |
| `--runs-dir` / `--router-dir` | `runs` / auto | Where trained adapters live |
| `--quant` | `int4` | `int4` (QLoRA), `int8`, or `bf16` |
| `--fake` | off | Deterministic stub answers, no model loading |
| `--model-dir` | — | Serve an exported virtual-model folder **or a `.gguf` tunnel** instead of a runs/ tree |
| `--cache-size` / `--no-cache` | `256` | Bounded LRU answer cache |
| `--parallel` | `4` | Expert inference threads |
| `--max-inflight` | `32` | In-flight requests before `503 server busy` |
| `--max-experts` | config / 4 | Cap experts activated per query (0 = uncapped) |
| `--verbose` | off | Log every request to stderr |

## Training the experts

Order matters: **train experts first** — router verification and `train-tune`
both read expert adapters from `runs/`.

```bash
merino train
```

The menus (up/down arrows, saved config) ask: registry file path → provider
host/port (models auto-listed from `/v1/models` if reachable) → quantization
(INT4 default) → optional area/level filter. Areas and L1–L5 levels are
**training-order metadata only**: experts train strictly in `training_order`.

Per expert, per round:

1. Scrape seed URLs (override with `--seeds-file`).
2. Teacher generates ~`--batch-size` (default 32, "a few dozen") Q&A pairs.
3. Each pair is re-verified by a second teacher pass and must be corroborated
   by ≥ 2 **actually fetched** sources (anti-hallucination: content overlap is
   checked, not citations trusted).
4. Pairs are deduped against every question trained so far.
5. The teacher — told its own model name — monitors stats and calls whether
   to continue or end the expert's data collection.
6. RL training (trl GRPO): prompt = question only, completion = answer only.
7. **Eval gate:** 15% holdout of verified pairs; accuracy below
   `--retention-threshold` (default 0.8) marks the expert `retain: false`.
   An expert is kept only with a distinct, measurable contribution.

### Non-interactive (CI / scripting)

```bash
python run_pipeline.py --no-menu \
  --registry /path/to/merino_experts.json \
  --host localhost --port 8888 --teacher-model Qwen/Qwen4-35B-A3B \
  --quant int4 --student-model Qwen/Qwen4-35B-A3B \
  --area coding --levels L1,L2
```

### Run controls

`--dry-run` (print the plan, train nothing) · `--only CODING-L1-01,MATH-L2-03` ·
`--retry-failed` (rerun just the dropped experts) · `--search` (fuzzy-pick
experts) · `--force` (redo an already-trained expert) · `--rescrape` ·
`--seed` (fixed seeds) · experts with existing `metrics.json` are skipped, so
long runs are checkpoint/resume-safe.

## Training the router & tuning

```bash
merino train-router    # after experts are trained
merino train-tune      # joint RL of router + student, last step
```

**Router:** same discipline end to end — scrape → teacher proposes routing
assignments (query → expert IDs + reference answer) → independent teacher
verification → **empirical check** where the candidate experts are actually
run with their adapters and must reproduce the reference answer from ≥ 2 of
them → dedup → teacher monitor/stop-call → GRPO RL where reward = routing-set
accuracy (partial Jaccard credit, penalty for activating too many experts).
`--demo` prints which experts the trained router activates for sample queries.

**Tune:** merges every verified expert dataset, tunes the router against gold
routing, then tunes the student on all merged Q&A with the router-activated
experts in the prompt context — final answers are graded against the full
verified corpus, not one expert.

## Exporting a virtual model

```bash
merino export --out merino-moe --name merino-moe
merino serve --model-dir merino-moe
```

Writes a folder (`config.json` + `merino_manifest.json` + README) capturing
the base model, quant, router, composer, and the retained-experts list. When
a manifest lists `retained_experts`, the router may only activate those;
queries outside the retained set fall back to the base model.

### GGUF tunnel models (`merino gguf`)

```bash
merino gguf --name merino-moe --out-dir dist
merino serve --model-dir dist/merino-moe.gguf
```

`merino gguf` writes the stack as a **real GGUF v3 container** whose metadata
embeds the manifest (base model, quant, router, retained experts, max experts,
plus live **stats** computed from `runs/`: retained/dropped counts, router and
student state, data volume) — a *tunnel*: the file itself carries the model
blueprint, and requests are piped into tokenizer → router → experts by
`merino serve`. It also builds a drop-in zip (`<name>-gguf.zip`) with the
`.gguf`, launcher scripts (`start-tunnel.sh` / `.bat`) and an LM Studio
readme: unzip it into your models directory (`~/.lmstudio/models/<you>/`),
run the launcher, and point any OpenAI-compatible app at
`http://localhost:8899/v1`.

**Privacy:** the manifest is stored as an encoded blob, not plaintext JSON.
Casual inspection of the `.gguf` (strings, hex editor, LM Studio's file list)
shows only generic keys — model name, endpoint, base model, quant, expert
*count* — never expert ids/names, registry paths, or router locations.
(Obfuscation, not cryptography: the CLI holds the decoder.) The export is also
**automatic**: at the end of a successful `merino train` run, the stats are
computed and `runs/merino-moe.gguf` + drop-in zip are built with no manual
step (toggle: `merino config` → Train config → Automatic tunnel export).

## Turn-aware routing

The router does **not** switch experts on every message. A *turn* is one task
or topic:

- **follow-ups keep the expert set** — "okay thanks", "and the second
  derivative?", short replies with shared words all stay on the current turn;
- **a new turn re-routes** — explicit markers ("new question: ..."), or a
  topic shift with no shared content words;
- **the next turn is prepped early** — while a turn is live, the router
  speculatively routes the recent conversation and warms the adapters for the
  likely next-turn experts in the background, so the switch is already paid
  for when the boundary fires.

Every response's `merino` field reports `turn_id`, `turn_switched`,
`turn_reason`, and `preloaded_next`. `merino ask` shows turns interactively:

```
? write a python function to sort
-> new turn 0  activated: CODING-L2-09, CODING-L4-14
? and add error handling
-> turn 0 (continuation prefix)  activated: CODING-L2-09, CODING-L4-14  [prepped next: ...]
```

The boundary decision is pluggable: `TurnManager` accepts a `boundary_fn`
that, once the router is trained on CONTINUE/NEW decisions, can replace the
hand-written heuristics without touching the serving path.

## Serving architecture

- **bounded answer cache** — normalized queries (lowercase, whitespace
  collapsed; session+turn aware) served from an LRU cache.
- **single-flight dedup** — concurrent *identical* queries compute **once**;
  the rest wait on that result. Kills cache stampedes.
- **parallel experts + fallback chain** — activated experts run on a thread
  pool; an expert that errors is reported in `failed_experts` instead of
  killing the request; if *every* activated expert fails, the bare base model
  answers.
- **backpressure** — `--max-inflight` bounds concurrent inferences; a
  saturated server answers `503 server busy` instead of spawning unbounded
  threads.
- **adapter memory cap** — the serving router LRU-evicts loaded adapters
  beyond 8, so speculative warming can't grow memory unbounded.
- **HTTP/1.1 keep-alive**, **per-expert latency stats** in `/metrics`,
  **speculative-route memo** (120s), **graceful SIGTERM/SIGINT drain**, and
  atomic config writes throughout.

Expert generation stays deliberately serialized (PEFT on a shared base model
isn't thread-safe); the thread pool, cache, single-flight and backpressure all
sit *around* that lock, so swapping in a parallel backend later (vLLM workers,
per-expert processes) only means replacing `_run_experts`.

## Configuration

`merino_config.json` (next to the CLI) persists host/port/teacher-model/quant
between runs; the train menus prefill from it. `merino config` opens an
interactive menu:

```bash
merino config            # menu: include new expert / swap router / max experts
merino config --show     # print the saved config without the menu
merino config --reset    # wipe it
```

- **Train config** — sub-menu for training defaults:
  - **Number type** — quantization to train at (INT4 default, INT8, BF16);
    the train pipeline prefills from it.
  - **RL rewards** — enter a rule and its reward value. Known names are
    wired into the trainers: `max_ratio` / `verbose_penalty` (expert RL),
    `partial_credit` / `bloat_penalty` (router RL). Unknown names are
    stored but have no effect yet.
  - **Experts list** — add/remove registry experts interactively: name,
    job (responsibility), urgency (L1–L5), area, objective, evaluation.
    Ids are auto-generated (`<AREA>-L<n>-<nn>`), validated before saving,
    and the registry path is configurable.
  - **Automatic tunnel export** — on/off for building `merino-moe.gguf`
    (with stats) at the end of every train run.
- **Include new expert** — copy a downloaded/exported expert folder into
  `runs/<slug>/`, deleting any old copy of the same expert first.
- **Swap router** — point serving at a different trained router directory
  (saved as `router_dir`, used by `merino serve` and future exports).
- **Max experts** — cap how many experts may be activated at once
  (saved as `max_experts`, applied by `merino serve` and exported models).

Corrupt config is auto-quarantined (`.bad`) by `merino doctor --fix`.

## `merino doctor`

Audits the whole setup: python version, heavy deps, config sanity, registry
integrity (unique ids, required fields), provider reachability (warn-only —
offline dry runs are valid), the `runs/` tree (corrupt `metrics.json`, bad
accuracy values, malformed `verified_qa.jsonl` lines, retained experts
missing adapters), and runtime feedback quality.

```bash
merino doctor          # report; exits non-zero on errors
merino doctor --fix    # repair what it can: corrupt files quarantined as
                       # .bad/.corrupt, missing dirs created, bad values
                       # dropped; a fixed setup exits 0
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `merino: command not found` after `install.sh` | Open a new terminal, or `source` your shell rc. Or run `./merino -h` in the `cli` folder. |
| `python >= 3.10 required` | The shim picks the newest python3.10+ it finds; set `PYTHON=/path/to/python3.12` to force one. |
| `cannot bind 0.0.0.0:8899` | Something else is on that port — pass `--port <other>`. |
| `cannot reach teacher at localhost:8888` | Start the teacher: `unsloth serve <model> --port 8888`. `merino doctor` checks this. |
| 4-bit training fails on macOS | `bitsandbytes` is Linux-CUDA only — use `--quant bf16` (MPS). |
| Training is slow / OOM | Lower `--batch-size`, or serve the teacher quantized. |
| An expert keeps failing its gate | `merino status --verbose` lists drops; `merino train --retry-failed` reruns them after more data. |
| Server saturated | Raise `--max-inflight`, or check `/metrics` for the hot expert via per-expert latency. |

## Project layout

| File | Purpose |
|---|---|
| `merino.py` | CLI entry: all subcommands, `-v`, help forwarding |
| `run_pipeline.py` | Launcher: menus + orchestration (scrape → QA → verify → RL → gate) |
| `train_router.py` | `merino train-router`: full-run MoE router training |
| `train_tune.py` | `merino train-tune`: joint RL of router + student |
| `routing.py` | Routing data format, router reward, runtime `Router` |
| `turns.py` | Turn detection, boundary heuristics, speculative next-turn prep |
| `serve.py` | OpenAI-compatible server: cache, single-flight, backpressure, feedback |
| `data_pipeline.py` | Scraping, dedup, batching, multi-source verification, stop-calls |
| `train_expert.py` | HF transformers + trl GRPO RL trainer; QLoRA INT4 default |
| `teacher_client.py` | OpenAI-compatible client for the teacher (retries + backoff) |
| `registry_parser.py` | Strict validator for `merino_experts.json`; ordering by `training_order` |
| `doctor.py` | `merino doctor [--fix]`: diagnose & repair |
| `ux.py` | Banners, colors, progress bars, pickers, atomic config, logging |
| `tui.py` | Stdlib arrow-key menus with non-TTY fallback |
| `version.py` | Single source of truth for the version |
| `install.sh` | One-time global install (macOS/Linux) |
| `merino.bat` | Windows launcher |
| `LICENSE` | Full AGPL-3.0 text |

## License

Copyright (C) 2026 Merino Contributors

This program is free software: you can redistribute it and/or modify it under
the terms of the **GNU Affero General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version.**

This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE. See the [GNU Affero General Public License](LICENSE)
for more details.

You should have received a copy of the GNU Affero General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.

**Why AGPL?** Merino is designed to be *run as a service* (`merino serve`
exposes it over the network). The AGPL's network clause means that if you
modify Merino and let users interact with it over the network — even without
distributing it — you must make the modified source available to them. That
keeps improvements to this stack flowing back rather than being locked away
in a closed service.
