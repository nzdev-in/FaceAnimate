#!/usr/bin/env bash
cd "$(dirname "$0")"
[ -x venv/bin/python ] || { echo "Run ./setup.sh first"; exit 1; }
( sleep 2; (command -v open >/dev/null && open http://127.0.0.1:5000) || (command -v xdg-open >/dev/null && xdg-open http://127.0.0.1:5000) ) >/dev/null 2>&1 &
venv/bin/python app.py
