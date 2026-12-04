
import os
import numpy as np

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)

# TEST 1 : prepare_data()
print("\n===== TEST 1 : PREPARE DATA =====")

X_train, X_test, y_train, y_test = prepare_data(
    "Churn_Modelling.csv"
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

assert len(X_train) == 8000
assert len(X_test) == 2000
print("TEST 1 PASSED")


# TEST 2 : train_model()
print("\n===== TEST 2 : TRAIN MODEL =====")

model = train_model(X_train, y_train)

assert hasattr(model, "predict")
print("TEST 2 PASSED")


# TEST 3 : evaluate_model()
print("\n===== TEST 3 : EVALUATE MODEL =====")

accuracy = evaluate_model(model, X_test, y_test)

assert 0 <= accuracy <= 1
print("TEST 3 PASSED")


# TEST 4 : save_model()
print("\n===== TEST 4 : SAVE MODEL =====")

filename = "churn_model_test.pkl"
save_model(model, filename)

assert os.path.isfile(filename)
print("TEST 4 PASSED")


# TEST 5 : load_model()
print("\n===== TEST 5 : LOAD MODEL =====")

loaded_model = load_model(filename)

original_predictions = model.predict(X_test)
loaded_predictions = loaded_model.predict(X_test)

assert np.array_equal(
    original_predictions,
    loaded_predictions
)

print("TEST 5 PASSED")


print("\n===== ALL 5 TESTS PASSED =====")
