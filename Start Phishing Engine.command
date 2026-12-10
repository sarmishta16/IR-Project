#!/bin/bash
# Double click this file in Finder to start the demo app (the first run installs the packages and builds the index)
cd "$(dirname "$0")"                                        # Run from the project folder
if [ ! -x .venv/bin/python ]; then                          # No usable environment yet
  echo "Creating a Python environment (first run only)..."  # Progress message
  python3 -m venv .venv || { echo "python3 not found: install it from python.org"; read; exit 1; }  # Create it or explain
fi
source .venv/bin/activate                                   # Use the private environment
echo "Installing packages (first run takes a few minutes)..."  # Progress message
python -m pip install --upgrade pip --progress-bar on      # Newer pip finds prebuilt wheels
python -m pip install -r requirements-app.txt --progress-bar on || { echo "Package install failed, see above"; read; exit 1; }  # App packages only
(sleep 8; until curl -s http://127.0.0.1:8000/api/stats >/dev/null; do sleep 3; done; open "http://127.0.0.1:8000") &  # Open the browser when the server answers
echo "Starting the engine. The first start builds the search index (about 2 minutes)."  # Instructions
echo "Close this window to stop it."                        # How to stop
python -m uvicorn app.main:app --port 8000                  # Run the web app
