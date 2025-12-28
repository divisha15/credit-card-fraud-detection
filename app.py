import os
print("Current working directory:", os.getcwd())
from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model and feature names
model = pickle.load(open("rf_fraud_model.pkl", "rb"))
features = pickle.load(open("model_features.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        input_data = []

        for feature in features:
            value = float(request.form[feature])
            input_data.append(value)

        input_df = pd.DataFrame([input_data], columns=features)
        result = model.predict(input_df)[0]

        prediction = "🚨 FRAUD TRANSACTION" if result == 1 else "✅ NORMAL TRANSACTION"

    return render_template("index.html", prediction=prediction, features=features)

if __name__ == "__main__":
    app.run(debug=True)
