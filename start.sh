#!/usr/bin/env bash
# Startet die Streamlit-UI des Trommelnoten-Transkriptors
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PORT="${PORT:-8501}"
HOST="${HOST:-0.0.0.0}"

if [ ! -d venv ]; then
  echo "Fehler: venv fehlt. Erstellen mit: python3 -m venv venv && venv/bin/pip install streamlit librosa mido" >&2
  exit 1
fi

echo "Starte Streamlit-UI auf http://localhost:${PORT}"
exec ./venv/bin/streamlit run app.py --server.headless true --server.port "$PORT" --server.address "$HOST"
