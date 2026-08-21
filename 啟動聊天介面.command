#!/bin/bash

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 was not found. Install Python 3 from https://www.python.org/downloads/macos/"
    read -r -p "Press Enter to close..."
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[1/2] Creating Python virtual environment..."
    python3 -m venv .venv || {
        echo "Failed to create the Python virtual environment."
        read -r -p "Press Enter to close..."
        exit 1
    }
fi

echo "[2/2] Installing required packages..."
".venv/bin/python" -m pip install -q -r requirements.txt || {
    echo "Failed to install required packages. Check your network connection."
    read -r -p "Press Enter to close..."
    exit 1
}

echo "Starting BDBU AI Assistant. Close this window to stop the server."
".venv/bin/python" -m streamlit run app.py --server.headless false --server.port 8501
