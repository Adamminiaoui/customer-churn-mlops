ATELIER 3 — PREFECT (Python 3.10, Ubuntu/VMware)

CONSERVEZ les fichiers de l'Atelier 2 existants :
model_pipeline.py, main.py, Churn_Modelling.csv, requirements.txt et venv/.
Décompressez ce ZIP directement dans ~/ml_project (pas dans un sous-dossier).

INSTALLATION + TEST COMPLET EN UNE COMMANDE :
  cd ~/ml_project
  source venv/bin/activate
  bash setup_atelier3.sh

AUTRES FLOWS :
  python pipeline_prefect.py --flow train
  python pipeline_prefect.py --flow evaluate
  python pipeline_prefect.py --flow code
  python pipeline_prefect.py --flow all

DÉPLOIEMENT LOCAL (optionnel, les étapes 5+ du PDF) :
  Terminal 1 : cd ~/ml_project && source venv/bin/activate && prefect server start
  Terminal 2 : cd ~/ml_project && source venv/bin/activate && prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api" && python deploiement_prefect.py
  Terminal 3 : cd ~/ml_project && source venv/bin/activate && prefect deployment ls
               prefect deployment run 'all/ml-pipeline-all'
  Interface : http://localhost:4200 (dans le navigateur Ubuntu)
  Une seule planification est activée : all avec cron 0 2 * * * ; vérifier le fuseau horaire dans Prefect.
  Les autres déploiements attendent un lancement manuel.
  Gardez les terminaux 1 et 2 ouverts pendant les tests des déploiements.

GIT REMOTE (étape 6 du PDF) : à traiter séparément après validation du flow.
Ne publiez jamais le dossier venv/, les datasets privés, ni des identifiants.

NOTE TECHNIQUE :
- Le fichier pipeline_prefect.py importe directement les cinq fonctions
  de model_pipeline.py (elles ne sont pas réexportées par main.py).
- Les vérifications de qualité et sécurité n'analysent que
  model_pipeline.py, main.py, pipeline_prefect.py, comme demandé dans le PDF.
- Le formatage Black modifie ces trois fichiers. Conservez une copie si besoin.
- Sous-processus : chemins et paramètres codés explicitement, sans shell.
- Le test suppose le dataset de 10 000 lignes de Churn_Modelling.csv.
