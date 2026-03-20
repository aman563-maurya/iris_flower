from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# ==============================
# Load Model Safely
# ==============================
MODEL_PATH = "iris_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file not found! Make sure model.pkl exists.")

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


# ==============================
# Home Route
# ==============================
@app.route("/")
def home():
    return render_template("index.html")


# ==============================
# Prediction Route
# ==============================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form values
        sepal_length = float(request.form.get("sepal_length"))
        sepal_width = float(request.form.get("sepal_width"))
        petal_length = float(request.form.get("petal_length"))
        petal_width = float(request.form.get("petal_width"))

        # Create numpy array
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

        # Make prediction
        prediction = model.predict(features)

        # Agar numeric output (0,1,2) aa raha ho
        if isinstance(prediction[0], (int, np.integer)):
            species = ['Setosa', 'Versicolor', 'Virginica']
            result = species[prediction[0]]
        else:
            result = prediction[0]

        return render_template(
            "index.html",
            prediction_text=f"🌸 Predicted Flower: {result}"
        )

    except ValueError:
        return render_template(
            "index.html",
            prediction_text="⚠ Please enter valid numeric values."
        )

    except Exception as e:
        print("Error:", e)
        return render_template(
            "index.html",
            prediction_text="⚠ Unexpected error occurred. Check terminal."
        )


# ==============================
# Run App
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
