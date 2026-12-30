# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""UX helpers: colors, banners, progress bars, searchable pickers, config, logging.

Everything degrades gracefully: colors off when not a TTY or NO_COLOR is set,
numbered fallback for interactive widgets on non-TTY stdin (like tui.py).
"""
import json
import os
import sys
import time

CONFIG_PATH = "merino_config.json"
_LOG_FH = None
_T0 = time.time()


# ---------------- colors ----------------
_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _c(code, s):
    return f"\x1b[{code}m{s}\x1b[0m" if _COLOR else s


def green(s):  return _c(32, s)
def red(s):    return _c(31, s)
def yellow(s): return _c(33, s)
def cyan(s):   return _c(36, s)
def dim(s):    return _c(2, s)
def bold(s):   return _c(1, s)


# ---------------- status lines ----------------
def banner(title):
    bar = "\u2550" * 62
    print()
    print(cyan(bar))
    print(cyan("  ") + bold(title))
    print(cyan(bar))


def ok(msg):    print(f"  {green('OK')}  {msg}")
def info(msg):  print(f"  {cyan('->')}  {msg}")
def warn(msg):  print(f"  {yellow('!!')}  {yellow(msg)}")
def err(msg):   print(f"  {red('XX')}  {red(msg)}", file=sys.stderr)


def progress(current, total, label=""):
    """Inline progress bar; prints once per call. current is 1-based."""
    width = 30
    filled = int(width * current / max(total, 1))
    bar = "#" * filled + "-" * (width - filled)
    elapsed = int(time.time() - _T0)
    sys.stdout.write(f"\r  {cyan('[')}{green(bar)}{cyan(']')} "
                     f"{current}/{total} {dim(label)} ({elapsed}s)   ")
    sys.stdout.flush()


def elapsed():
    s = int(time.time() - _T0)
    return f"{s // 60}m{s % 60:02d}s"


# ---------------- logging to runs/merino.log ----------------
def open_log(work_dir):
    global _LOG_FH
    os.makedirs(work_dir, exist_ok=True)
    path = os.path.join(work_dir, "merino.log")
    _LOG_FH = open(path, "a", encoding="utf-8", buffering=1)
    _LOG_FH.write(f"\n=== merino run {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    return path


def log(msg):
    if _LOG_FH:
        _LOG_FH.write(time.strftime("%H:%M:%S ") + msg + "\n")


# ---------------- saved config (stop retyping host/port/quant) ----------------
def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            pass
    return {}


def save_config(**kwargs):
    cfg = load_config()
    cfg.update({k: v for k, v in kwargs.items() if v is not None})
    # atomic: write a temp file, then swap — a crash mid-write can't corrupt
    # the user's saved config
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    os.replace(tmp, CONFIG_PATH)
    return cfg


# ---------------- searchable expert picker ----------------
def _picker_filtered(title, entries):
    """entries: list of (label, value). Type to filter, arrows to move, Enter.
    Returns the value or None (cancel). Non-TTY: numbered prompt."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(title)
        for i, (label, _) in enumerate(entries, 1):
            print(f"  {i}. {label}")
        while True:
            try:
                choice = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                return None
            if choice.isdigit() and 1 <= int(choice) <= len(entries):
                return entries[int(choice) - 1][1]
            if choice.lower() in ("q", "cancel"):
                return None
        
    import termios
    import tty

    shown = entries
    query = ""
    sel = 0

    def render():
        buf = ["\x1b[2J\x1b[H", bold(title), dim(f"  filter: {query or '(none)'}"), ""]
        start = 0
        if sel >= len(shown):
            sel = max(0, len(shown) - 1)
        for i, (label, _) in enumerate(shown[start:start + 20]):
            mark = " \u25b8" if start + i == sel else "  "
            buf.append(f"{mark} {label}")
        buf += ["", dim("type: filter | Up/Down: move | Enter: select | q: cancel")]
        sys.stdout.write("\n".join(buf))
        sys.stdout.flush()

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        render()
        while True:
            ch = sys.stdin.read(1)
            if ch in ("\x03", "\x04"):
                return None
            if ch == "\x1b":
                seq = sys.stdin.read(2)
                if seq == "[A" and sel > 0:
                    sel -= 1
                elif seq == "[B" and sel < len(shown) - 1:
                    sel += 1
            elif ch in ("\r", "\n"):
                return shown[sel][1] if shown else None
            elif ch in ("\x7f", "\b"):
                query = query[:-1]
                sel = 0
            elif ch == "q" and not query:
                return None
            elif 32 <= ord(ch) < 127:
                query += ch
                sel = 0
            q = query.lower()
            shown = [e for e in entries if not q or q in e[0].lower()] if q else entries
            render()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.stdout.write("\n")
        sys.stdout.flush()


def expert_picker(title, experts):
    """experts: list with .id/.name/.area/.level attrs -> returns single expert or None."""
    entries = [(f"{e.training_order:>3}  {e.id:<24} [{e.area} {e.level}] {e.name}", e)
               for e in experts]
    pick = _picker_filtered(title, entries)
    return pick
