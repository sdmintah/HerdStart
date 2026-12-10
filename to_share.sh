#!/bin/bash
# Set up the HerdStat conda environment on any machine (share this file + environment.yml).
#   bash to_share.sh                 # create (or update) the 'herdstat' env and check it
#   bash to_share.sh --export        # also write herdstat_lock.yml (exact versions of everything)
# Then:  conda activate herdstat
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
YML="$HERE/environment.yml"
ENV=herdstat
[[ -f "$YML" ]] || { echo "environment.yml not found next to this script ($HERE)" >&2; exit 1; }
command -v conda >/dev/null || { echo "conda not found - install Miniconda/Anaconda first" >&2; exit 1; }

# keep pip from reusing packages in ~/.local instead of installing them into the env
export PYTHONNOUSERSITE=1

if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  echo "Updating existing '$ENV' env from $YML"
  conda env update -n "$ENV" -f "$YML" --prune
else
  echo "Creating '$ENV' env from $YML (a few minutes)"
  conda env create -f "$YML"
fi

PY=$(conda run -n "$ENV" python -c "import sys; print(sys.executable)")
"$PY" -I -c "
import streamlit, plotly, pandas, numpy, scipy, sklearn, statsmodels, matplotlib, pyarrow, openpyxl, PIL, huggingface_hub
print('OK  streamlit', streamlit.__version__, '| pandas', pandas.__version__, '| numpy', numpy.__version__,
      '| scikit-learn', sklearn.__version__, '| scipy', scipy.__version__, '| statsmodels', statsmodels.__version__,
      '| plotly', plotly.__version__, '| huggingface_hub', huggingface_hub.__version__)"

if [[ "${1:-}" == "--export" ]]; then
  conda env export -n "$ENV" --no-builds | grep -v '^prefix:' > "$HERE/herdstat_lock.yml"
  echo "Wrote $HERE/herdstat_lock.yml"
fi

echo
echo "Ready. Use it with:  conda activate $ENV"
echo "Python for scripts:   $PY"
