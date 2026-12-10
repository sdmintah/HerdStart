#!/bin/bash
# Download the rest of MmCows (everything except the top-level zips) from Hugging Face.
#
# Needs internet, so run it on a machine that has internet access, inside tmux (or nohup)
# so it survives disconnects:
#
#   tmux new -s mmcows_rest
#   bash scripts/00b_download_rest.sh
#   (detach: Ctrl-b then d;  reattach: tmux attach -t mmcows_rest)
#
# or:  nohup bash .../00b_download_rest.sh > .../logs/00b_download_rest.log 2>&1 &
#
# Safe to re-run: files already downloaded are skipped, partial ones resume.
# Optional: `export HF_TOKEN=hf_xxx` first for higher rate limits.
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder

# needs the hf CLI (pip install huggingface_hub) on PATH, e.g. inside the herdstat env
export HF_HUB_DISABLE_PROGRESS_BARS=1   # keep the log readable

DEST=$ROOT/mmcows
LOG=$ROOT/logs/00b_download_rest_progress.log
mkdir -p "$DEST" "$(dirname "$LOG")"

# Smallest first, so the useful subsets land early. Approx sizes:
FOLDERS=(
  1s_interval_images_3hr        #   31 GB
  15s_interval_combined_videos  #   45 GB
  #uwb_synced_images             #  323 GB
  #1s_interval_images            # 3283 GB
)

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

log "Free space: $(df -h "$DEST" | awk 'NR==2{print $4}')"
for f in "${FOLDERS[@]}"; do
  for attempt in 1 2 3 4 5; do
    log "START $f (attempt $attempt)"
    if hf download neis-lab/mmcows --repo-type dataset \
         --include "${f}/*" --local-dir "$DEST"; then
      log "DONE  $f  ($(du -sh "$DEST/$f" | cut -f1))"
      break
    fi
    log "FAILED $f attempt $attempt; retrying in 60 s"
    sleep 60
    [[ $attempt -eq 5 ]] && { log "GIVING UP on $f"; exit 1; }
  done
done
log "ALL DONE. Total: $(du -sh "$DEST" | cut -f1)"
