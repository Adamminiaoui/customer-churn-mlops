"""Tests unitaires légers des cinq fonctions de l'Atelier 2."""

import numpy as np
import pytest

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


@pytest.fixture(scope="module")
def dataset():
    return prepare_data("Churn_Modelling.csv")


@pytest.fixture(scope="module")
def model_and_data(dataset):
    X_train, X_test, y_train, y_test = dataset
    return train_model(X_train, y_train), X_test, y_test


def test_prepare_data(dataset):
    X_train, X_test, y_train, y_test = dataset
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == 10000
    assert "Exited" not in X_train.columns


def test_train_model(model_and_data):
    model, X_test, _ = model_and_data
    assert len(model.predict(X_test.iloc[:3])) == 3


def test_evaluate_model(model_and_data):
    model, X_test, y_test = model_and_data
    accuracy = evaluate_model(model, X_test, y_test)
    assert 0 <= accuracy <= 1


def test_save_and_load_model(model_and_data, tmp_path):
    model, X_test, _ = model_and_data
    filename = str(tmp_path / "churn_test.pkl")
    save_model(model, filename)
    restored = load_model(filename)
    assert np.array_equal(model.predict(X_test), restored.predict(X_test))
