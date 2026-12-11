#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="$HOME/.local/bin"
TARGET="$ROOT_DIR/scripts/lumenbench"
LINK_PATH="$BIN_DIR/lumenbench"

mkdir -p "$BIN_DIR"
chmod +x "$TARGET" "$ROOT_DIR/scripts/dev.sh"

ln -sf "$TARGET" "$LINK_PATH"
echo "[install-cli] Linked $LINK_PATH -> $TARGET"
if [[ ! -x "$LINK_PATH" ]]; then
  cat > "$LINK_PATH" <<EOF
#!/usr/bin/env bash
exec bash "$TARGET" "\$@"
EOF
  chmod +x "$LINK_PATH"
  echo "[install-cli] Installed executable wrapper at $LINK_PATH"
fi
echo "[install-cli] Ready! Run 'lumenbench --help' from anywhere."
