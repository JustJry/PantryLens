#!/bin/sh
set -eu
cd "$(dirname "$0")"
for candidate in .venv/bin/python python3.12 python3.11 python3 \
  /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 \
  /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in [(3,11),(3,12)])' 2>/dev/null; then
    exec "$candidate" start.py
  fi
done
echo "请先安装 64 位 Python 3.12 或 3.11，具体步骤见 README.md。" >&2
exit 1
