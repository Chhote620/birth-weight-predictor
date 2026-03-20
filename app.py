from flask import Flask, request, render_template
import pandas as pd
import pickle

app = Flask(__name__)

# --- 1. Model ko Global level par load karein (Sirf ek baar) ---
# Isse speed badh jayegi aur memory bachegi
try:
    with open("dataset/model/model.pkl", 'rb') as obj:
        model = pickle.load(obj)
except FileNotFoundError:
    print("Error: model.pkl file nahi mili! Check karein ki file app.py ke sath hi hai.")
def get_cleaned_data(form_data):
    # Form se data nikal kar float/int mein convert karna
    # .get() use karna safe hota hai taaki agar koi field missing ho toh crash na ho
    cleaned_data = {
        "gestation": [float(form_data.get('gestation', 0) or 0)],
        "parity": [int(form_data.get('parity', 0) or 0)],
        "age": [float(form_data.get('age', 0) or 0)],
        "height": [float(form_data.get('height', 0) or 0)],
        "weight": [float(form_data.get('weight', 0) or 0)],
        "smoke": [float(form_data.get('smoke', 0) or 0)]
    }
    return cleaned_data

@app.route('/', methods=['GET'])
def home():
    return render_template("index.html")

@app.route("/predict", methods=['POST'])
def get_prediction():
    try:
        # User se data lena
        baby_data_form = request.form
        baby_data_cleaned = get_cleaned_data(baby_data_form)

        # DataFrame mein convert karna
        baby_df = pd.DataFrame(baby_data_cleaned)

        # Prediction karna (Model pehle se loaded hai)
        prediction_array = model.predict(baby_df)
        
        # model.predict hamesha ek list/array deta hai, isliye uska pehla element [0] nikalna hoga
        prediction = round(float(prediction_array[0]), 2)

        # Result ke saath index.html wapas bhej dena
        return render_template("index.html", prediction=prediction)
    
    except Exception as e:
        # Agar koi error aaye (jaise empty input), toh error dikhaye
        return render_template("index.html", prediction=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
    