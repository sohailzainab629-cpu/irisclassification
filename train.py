from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

iris = load_iris()

x = iris.data
y = iris.target

X_train, X_test, y_train, y_test, = train_test_split(x,y,test_size = 0.2)

model = RandomForestClassifier(
    n_estimators = 100,
    random_state = 42
)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test,y_pred)
print(f"Accuracy: {accuracy}")

model_bundle = {
    "model": model,
    "target_names": iris.target_names,
    "accuracy": accuracy,
    "version": "1.0"
}

joblib.dump(model_bundle, "model.pkl")

