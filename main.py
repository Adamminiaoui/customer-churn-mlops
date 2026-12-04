import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    """
    Execute le pipeline Machine Learning.
    """

    parser = argparse.ArgumentParser(description="Customer Churn ML Pipeline")

    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="Chemin vers le fichier CSV"
    )

    parser.add_argument(
        "--action",
        choices=["train", "evaluate"],
        default="train",
        help="Action a executer",
    )

    parser.add_argument("--model", default="churn_model.pkl", help="Chemin du modele")

    args = parser.parse_args()

    # Preparation des donnees
    X_train, X_test, y_train, y_test = prepare_data(args.data)

    if args.action == "train":

        # Entrainement
        model = train_model(X_train, y_train)

        # Evaluation
        evaluate_model(model, X_test, y_test)

        # Sauvegarde
        save_model(model, args.model)

    elif args.action == "evaluate":

        # Charger le modele existant
        model = load_model(args.model)

        # Evaluer le modele
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
