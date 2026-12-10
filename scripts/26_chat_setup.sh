#!/bin/bash
# 26 setup - turn on 💬 Ask HerdStart. Run ONCE on a machine with internet access.
#   bash scripts/26_chat_setup.sh
# Installs into the herdstat env:
#   anthropic               - Claude API SDK (answers; reads photos)
#   streamlit-mic-recorder  - 🎤 button; speech -> text happens in the farmer's BROWSER
#                             (Web Speech API: Chrome / Edge / Safari send the audio to their
#                             own speech service). Claude itself takes no audio.
# Then give the app a credential and restart it:
#   export ANTHROPIC_API_KEY=...        (or: ant auth login)
#   bash scripts/16_run_app.sh
set -euo pipefail
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
export PYTHONNOUSERSITE=1
"$PY" -m pip install "anthropic>=1.1,<2" "streamlit-mic-recorder>=0.0.8"
"$PY" -I -c "import anthropic, streamlit_mic_recorder; print('ok · anthropic', anthropic.__version__)"
if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
  echo "Note: ANTHROPIC_API_KEY is not set in this shell. Set it (or run 'ant auth login')"
  echo "before starting the app, or the assistant will say it has no credential."
fi
