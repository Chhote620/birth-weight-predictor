from flask import Flask, request, jsonify, render_template
import pandas as pd
import pickle

app = Flask(__name__)

def get_cleaned_data(form_data):
    gestation = float(form_data.get('gestation', 0))
    parity = int(form_data.get('parity', 0))
    age = float(form_data.get('age', 0))
    height = float(form_data.get('height', 0))
    weight = float(form_data.get('weight', 0))
    smoke = float(form_data.get('smoke', 0))

    return {
        "gestation": [gestation],
        "parity": [parity],
        "age": [age],
        "height": [height],
        "weight": [weight],
        "smoke": [smoke]
    }

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if request.form:
        data = request.form
    else:
        data = request.get_json()

    cleaned_data = get_cleaned_data(data)
    df = pd.DataFrame(cleaned_data)

    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    prediction = model.predict(df)
    prediction = round(float(prediction[0]), 2)

    if request.is_json:
        return jsonify({"prediction": prediction})

    return render_template("index.html", prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
    