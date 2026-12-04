#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f model_pipeline.py || ! -f main.py || ! -f Churn_Modelling.csv ]]; then
    echo "ERREUR : installer dans ~/ml_project à côté de model_pipeline.py, main.py, Churn_Modelling.csv" >&2
    exit 1
fi
if [[ ! -f requirements.txt ]]; then
    echo "ERREUR : requirements.txt (Atelier 1) introuvable" >&2
    exit 1
fi
if ! grep -Eq '^prefect([=<>!~]|$)' requirements.txt; then
    echo 'prefect==3.8.8' >> requirements.txt
fi
python -m pip install -r requirements_atelier3.txt
python pipeline_prefect.py --flow all
