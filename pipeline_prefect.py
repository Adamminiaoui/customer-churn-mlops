"""Atelier 3 : orchestration Prefect du projet Customer Churn.

Commande : python pipeline_prefect.py --flow all
"""

import argparse
import importlib.util
import subprocess  # nosec B404 - outils locaux avec arguments fixes et sans shell
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

ROOT = Path(__file__).resolve().parent
CODE_FILES = ("model_pipeline.py", "main.py", "pipeline_prefect.py")


def run_tool(*args):
    """Lancer une commande Python locale ; l'échec arrête le flow."""
    subprocess.run(  # nosec B603 - chemin Python et arguments contrôlés, shell=False
        [sys.executable, *args], cwd=ROOT, check=True
    )


@task(name="Installer ou vérifier les dépendances", log_prints=True)
def install_dependencies():
    """Installer uniquement les dépendances d'atelier manquantes."""
    packages = {
        "prefect": "prefect",
        "black": "black",
        "ruff": "ruff",
        "bandit": "bandit",
        "pytest": "pytest",
    }
    missing = [
        name
        for name, module in packages.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        print("Installation :", ", ".join(missing))
        run_tool("-m", "pip", "install", "-r", "requirements_atelier3.txt")
    else:
        print("Dépendances déjà disponibles")


@task(name="Formatage Black", log_prints=True)
def format_code():
    """Formater uniquement les trois fichiers exigés par l'atelier."""
    run_tool("-m", "black", *CODE_FILES)
    print("Formatage terminé")


@task(name="Qualité Ruff", log_prints=True)
def check_quality():
    """Vérifier les erreurs Python et les imports inutilisés."""
    run_tool("-m", "ruff", "check", "--select", "E4,E7,E9,F", *CODE_FILES)
    print("Contrôle qualité validé")


@task(name="Sécurité Bandit", log_prints=True)
def check_security():
    """Analyser uniquement les trois fichiers Python du projet."""
    run_tool("-m", "bandit", "-q", *CODE_FILES)
    print("Contrôle de sécurité terminé")


@task(name="Tests unitaires Pytest", log_prints=True)
def run_unit_tests():
    """Exécuter le jeu de tests du projet Customer Churn."""
    run_tool("-m", "pytest", "-q", "test_model_pipeline.py")
    print("Tests unitaires réussis")


@task(name="Préparation des données", log_prints=True)
def prepare_task(data_path):
    """Charger et découper le jeu de données."""
    return prepare_data(data_path)


@task(name="Entraînement", log_prints=True)
def train_task(X_train, y_train):
    """Entraîner le modèle du notebook modularisé."""
    return train_model(X_train, y_train)


@task(name="Évaluation", log_prints=True)
def evaluate_task(model, X_test, y_test):
    """Produire les métriques de classification."""
    return evaluate_model(model, X_test, y_test)


@task(name="Sauvegarde du modèle", log_prints=True)
def save_task(model, model_path):
    """Sauvegarder le modèle avec joblib."""
    save_model(model, model_path)
    return model_path


@task(name="Chargement du modèle", log_prints=True)
def load_task(model_path):
    """Recharger un modèle déjà sauvegardé."""
    return load_model(model_path)


@task(name="Prédiction", log_prints=True)
def predict_task(model, X_test):
    """Afficher cinq prédictions de churn."""
    predictions = model.predict(X_test.head(5))
    print("5 prédictions Exited (0/1) :", predictions.tolist())
    return predictions.tolist()


@flow(name="code", log_prints=True)
def code_flow():
    """Installer, formater, contrôler et tester les fichiers."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train", log_prints=True)
def train_flow(data_path="Churn_Modelling.csv", model_path="churn_model.pkl"):
    """Préparer, entraîner et sauvegarder pour permettre evaluate."""
    X_train, _, y_train, _ = prepare_task(data_path)
    model = train_task(X_train, y_train)
    save_task(model, model_path)


@flow(name="evaluate", log_prints=True)
def evaluate_flow(data_path="Churn_Modelling.csv", model_path="churn_model.pkl"):
    """Recharger et évaluer un modèle existant."""
    _, X_test, _, y_test = prepare_task(data_path)
    model = load_task(model_path)
    evaluate_task(model, X_test, y_test)
    predict_task(model, X_test)


@flow(name="all", log_prints=True)
def all_flow(data_path="Churn_Modelling.csv", model_path="churn_model.pkl"):
    """Code + préparation + entraînement + évaluation + sauvegarde + prédiction."""
    code_flow()
    X_train, X_test, y_train, y_test = prepare_task(data_path)
    model = train_task(X_train, y_train)
    evaluate_task(model, X_test, y_test)
    save_task(model, model_path)
    predict_task(model, X_test)


@task(name="Démarrer FastAPI", log_prints=True)
def start_api_task():
    """Lancer Uvicorn en arrière-plan, avec un journal local."""
    import socket
    import time

    host, port = "127.0.0.1", 8000
    with socket.socket() as conn:
        if conn.connect_ex((host, port)) == 0:
            print("Un service utilise déjà http://127.0.0.1:8000")
            return

    output_path = ROOT / "uvicorn.log"
    with output_path.open("ab") as output:
        proc = subprocess.Popen(  # nosec B603 - commande Python locale fixe
            [sys.executable, "-m", "uvicorn", "app:app", "--host", host,
             "--port", str(port)],
            cwd=ROOT, stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
        )
    for _ in range(40):
        if proc.poll() is not None:
            raise RuntimeError(f"Uvicorn s'est arrêté; voir {output_path}")
        with socket.socket() as conn:
            conn.settimeout(0.25)
            if conn.connect_ex((host, port)) == 0:
                print("API prête : http://127.0.0.1:8000/docs")
                return
        time.sleep(0.25)
    raise RuntimeError(f"API non disponible; voir {output_path}")


@flow(name="api", log_prints=True)
def api_flow():
    """Flow Prefect qui démarre le service REST en tâche détachée."""
    start_api_task()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Atelier 3 : pipeline Prefect")
    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "evaluate", "code", "api"],
        default="all",
    )
    parser.add_argument("--data", default="Churn_Modelling.csv")
    parser.add_argument("--model", default="churn_model.pkl")
    args = parser.parse_args()
    # Voyager dans ~/ml_project sans dépendre du dossier courant du terminal.
    data_path = str((ROOT / args.data).resolve())
    model_path = str((ROOT / args.model).resolve())
    if args.flow == "all":
        all_flow(data_path, model_path)
    elif args.flow in ("train", "entrainement"):
        train_flow(data_path, model_path)
    elif args.flow == "evaluate":
        evaluate_flow(data_path, model_path)
    elif args.flow == "api":
        api_flow()
    else:
        code_flow()
