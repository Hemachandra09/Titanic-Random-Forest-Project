"""
predict.py
----------
OPTIONAL demo: loads the saved Joblib model and predicts survival for one
example passenger. Run this AFTER main.py has created the model:

    python predict.py

You can edit the passenger details below and run it again.
"""

import joblib
import pandas as pd

from src import config
from src.preprocessing import add_new_features

if not config.MODEL_PATH.exists():
    print("Model not found. Please run 'python main.py' first.")
    raise SystemExit(1)

model = joblib.load(config.MODEL_PATH)

# ---- Edit these details to try different passengers -----------------------
passenger = pd.DataFrame([{
    "PassengerId": 0,
    "Pclass": 1,               # 1, 2 or 3
    "Name": "Doe, Mrs. Jane",  # title (Mr / Mrs / Miss / Master) is used
    "Sex": "female",           # "male" or "female"
    "Age": 29,
    "SibSp": 0,
    "Parch": 0,
    "Ticket": "X",
    "Fare": 80.0,
    "Cabin": "B20",
    "Embarked": "S",           # C, Q or S
}])

passenger = add_new_features(passenger)
X_new = passenger.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

prediction = model.predict(X_new)[0]
probability = model.predict_proba(X_new)[0][1]

print("Prediction:", "SURVIVED" if prediction == 1 else "DID NOT SURVIVE")
print(f"Probability of survival: {probability * 100:.1f}%")
