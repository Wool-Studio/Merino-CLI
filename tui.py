# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""Tiny stdlib arrow-key menus (up/down + Enter). No dependencies.

Falls back to numbered prompts when stdin is not a TTY (e.g. piped runs).
"""
import sys


def _numbered(title, options):
    print(title)
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    while True:
        try:
            choice = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        if choice.lower() in ("q", "cancel"):
            return None
        print("Invalid choice.")


def arrow_menu(title: str, options: list, default: int = 0):
    """Show an up/down selectable menu. Returns the chosen option or None (cancel)."""
    if not options:
        return None
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return _numbered(title, options)

    import termios
    import tty

    sel = max(0, min(default, len(options) - 1))

    def render():
        buf = ["\x1b[2J\x1b[H", title, ""]
        for i, opt in enumerate(options):
            mark = " \u25b8" if i == sel else "  "
            buf.append(f"{mark} {opt}")
        buf += ["", "Up/Down: move   Enter: select   q: cancel"]
        sys.stdout.write("\n".join(buf))
        sys.stdout.flush()

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        render()
        while True:
            ch = sys.stdin.read(1)
            if ch in ("q", "\x03", "\x04"):
                return None
            if ch in ("\r", "\n"):
                return options[sel]
            if ch == "\x1b":
                seq = sys.stdin.read(1)
                if seq == "[":
                    c2 = sys.stdin.read(1)
                    if c2 == "A":
                        sel = (sel - 1) % len(options)
                    elif c2 == "B":
                        sel = (sel + 1) % len(options)
                render()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.stdout.write("\x1b[2J\x1b[H")
        sys.stdout.flush()


def ask(prompt: str, default: str = "", validator=None):
    """Free-text prompt with optional default and validation."""
    suffix = f" [{default}]" if default else ""
    while True:
        try:
            value = input(f"{prompt}{suffix}: ").strip()
        except (EOFError, KeyboardInterrupt):
            return default or None
        if not value:
            value = default
        if validator is None or validator(value):
            return value
        print("Invalid input, try again.")


def confirm(prompt: str, default_yes: bool = True) -> bool:
    tag = "Y/n" if default_yes else "y/N"
    while True:
        try:
            ans = input(f"{prompt} ({tag}): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return default_yes
        if not ans:
            return default_yes
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("Please answer y or n.")
