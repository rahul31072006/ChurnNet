from flask import Flask, render_template, request
import joblib
import numpy as np

# Flask App
app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static"
)

# Load Model and Scaler
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")


# Home Route
@app.route("/")
def home():
    return render_template("index.html")


# Prediction Route
@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get form data
        age = request.form["age"]
        gender = request.form["gender"]
        tenure = request.form["tenure"]
        monthlycharge = request.form["monthlycharge"]

        # Convert values
        age_int = int(age)
        tenure_int = int(tenure)
        monthlycharge_float = float(monthlycharge)

        # Convert gender
        gender_selected = 1 if gender == "Female" else 0

        # Input array
        X = np.array([
            [
                age_int,
                gender_selected,
                tenure_int,
                monthlycharge_float
            ]
        ])

        # Scale
        X_scaled = scaler.transform(X)

        # Predict
        prediction = model.predict(X_scaled)[0]

        # Result
        if prediction == 1:
            result = "⚠ Customer is likely to Churn"
        else:
            result = "✅ Customer is not likely to Churn"

        return render_template(
            "index.html",
            prediction_text=result,
            age=age,
            gender=gender,
            tenure=tenure,
            monthlycharge=monthlycharge
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


# Run App
if __name__ == "__main__":
    app.run(debug=True)