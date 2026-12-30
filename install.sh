#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
# One-time install so `merino -h` works from ANY directory (no pip required).
# 1. symlinks the ./merino shim into ~/.local/bin (or $MERINO_BIN)
# 2. adds that dir to your shell rc PATH if it isn't there already
set -e
DIR=$(cd "$(dirname "$0")" && pwd)
BIN="${MERINO_BIN:-$HOME/.local/bin}"
DEST="${MERINO_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/merino}"

mkdir -p "$DEST" "$BIN"
# replace previous install contents (files, not the dir itself)
find "$DEST" -mindepth 1 -maxdepth 1 -exec rm -rf {} + 2>/dev/null || true
cp -R "$DIR/." "$DEST/"
# ensure entry points are executable even if the unpacker dropped the bit
for m in merino install.sh; do
  [ -f "$DEST/$m" ] && chmod +x "$DEST/$m" || true
done
ln -sf "$DEST/merino" "$BIN/merino"

if ! echo ":$PATH:" | grep -q ":$BIN:"; then
  # one-time PATH fix: append to the user's shell rc
  case "$(basename "${SHELL:-/bin/sh}")" in
    zsh)  RC="$HOME/.zshrc" ;;
    bash) RC="$HOME/.bashrc" ;;
    *)    RC="$HOME/.profile" ;;
  esac
  LINE="export PATH=\"$BIN:\$PATH\""
  if ! grep -qF "$LINE" "$RC" 2>/dev/null; then
    echo "" >> "$RC"
    echo "$LINE  # merino" >> "$RC"
    echo "Added PATH line to $RC"
  fi
fi

echo "Installed to: $DEST"
echo "Command at:   $BIN/merino"
echo "Open a new terminal (or: source your shell rc), then: merino -h"
