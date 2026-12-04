import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def prepare_data(file_path="Churn_Modelling.csv"):
    """
    Charge et prepare les donnees pour le modele ML.
    """

    # 1. Charger les donnees
    df = pd.read_csv(file_path)

    # 2. Encoder la variable Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # 3. Supprimer les colonnes inutiles
    df = df.drop(columns=["Surname", "Geography", "RowNumber", "CustomerId"])

    # 4. Separer les variables
    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    # 5. Diviser les donnees
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """
    Entraine un modele Random Forest.
    """

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    print("Model trained successfully!")

    return model


def evaluate_model(model, X_test, y_test):
    """
    Evalue les performances du modele ML.
    """

    # Faire des predictions
    y_pred = model.predict(X_test)

    # Calculer l'accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", accuracy * 100, "%")

    # Matrice de confusion
    matrix = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(matrix)

    # Rapport de classification
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    return accuracy


def save_model(model, filename="churn_model.pkl"):
    """
    Sauvegarde le modele entraine.
    """

    joblib.dump(model, filename)

    print("Model saved successfully!")


def load_model(filename="churn_model.pkl"):
    """
    Charge un modele sauvegarde.
    """

    model = joblib.load(filename)

    print("Model loaded successfully!")

    return model


def predict(model, features):
    """Prédire avec un modèle déjà entraîné et les variables prétraitées."""
    return model.predict(features)
