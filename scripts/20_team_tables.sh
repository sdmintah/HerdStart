#!/bin/bash
#SBATCH -J mmcows_team
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 02:00:00
#SBATCH -o logs/20_team_tables_%j.log
# Runs the team's earlier code (team_repo/CDA_2026-main, unchanged) on our copy of the data:
#   src/mmcows.py            -> data/processed/mmcows_{hourly,daily}.csv  (barn zones: feed bunk,
#                               water, stalls, alley per cow-hour/day; movement; lying bouts)
#   analysis/explore_mmcows.py -> outputs/explore_mmcows/ (report.txt, fig1-4, deviations)
# HerdStat (16_app.py) reads mmcows_daily.csv for "time at feed bunk / water" on the cow profile.
#   sbatch scripts/20_team_tables.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
BASE=$ROOT
TEAM=$BASE/team_repo/CDA_2026-main
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
mkdir -p "$TEAM/data/raw"
[[ -e "$TEAM/data/raw/mmcows" ]] || ln -s "$BASE/mmcows" "$TEAM/data/raw/mmcows"   # their code expects this path
cd "$TEAM"
echo "== src/mmcows.py";             "$PY" -I src/mmcows.py
echo "== analysis/explore_mmcows.py"; "$PY" -I analysis/explore_mmcows.py
ls -la data/processed outputs/explore_mmcows
