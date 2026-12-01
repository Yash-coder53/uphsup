#!/usr/bin/env bash
# Linux / Termux / any shell:  bash start.sh
cd "$(dirname "$0")" || exit 1

if ! command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1; then
  echo "Python is not installed (Termux: pkg install python)"; exit 1
fi
PY=$(command -v python3 || command -v python)

if [ ! -f bot.env ] && [ ! -f .env ]; then
  echo "bot.env not found next to main.py"; exit 1
fi

echo "Installing packages..."
"$PY" -m pip install -r requirements.txt || { echo "pip install failed"; exit 1; }

# Restart on crashes; stop on startup/config errors (exit code 1 or 2).
while true; do
  "$PY" main.py
  code=$?
  if [ "$code" = "0" ] || [ "$code" = "1" ] || [ "$code" = "2" ]; then
    echo "Stopped (exit code $code)."; exit $code
  fi
  echo "Crashed (code $code). Restarting in 5 seconds..."; sleep 5
done
