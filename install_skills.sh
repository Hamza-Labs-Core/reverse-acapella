#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/skills/reverse-acapella/SKILL.md"
for DIR in \
  "$HOME/.gemini/config/skills/reverse-acapella" \
  "$HOME/.claude/skills/reverse-acapella" \
  "$HOME/.codex/skills/reverse-acapella" \
  "$HOME/.agents/skills/reverse-acapella"; do
  mkdir -p "$DIR"
  cp "$SRC" "$DIR/SKILL.md"
  echo "Installed skill -> $DIR/SKILL.md"
done
