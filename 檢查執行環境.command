#!/bin/bash
set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
if [ ! -x ".venv/bin/python" ]; then
    echo "Run 啟動聊天介面.command once to create the environment."
    read -r -p "Press Enter to close..."
    exit 1
fi
".venv/bin/python" -m src.bdbu_agent.doctor --online
read -r -p "Press Enter to close..."
