from flask import Flask, render_template, request, jsonify , url_for , redirect
import pickle
import pandas as pd

app=Flask(__name__)

le1_Occupation=pickle.load(open("le1_Occupation.pkl","rb"))
le2_sleep=pickle.load(open("le2_sleep.pkl","rb"))
scaler=pickle.load(open("scaler.pkl","rb"))
model=pickle.load(open("model.pkl","rb"))

@app.route('/')
def index():
  return render_template('index.html')



@app.route('/predict', methods=['POST'])
def predict():
    # 1. Collect form data
    gender = request.form.get('gender')
    age = request.form.get('age')
    occupation = request.form.get('occupation')
    sleep_duration = request.form.get('sleep_duration')
    physical_activity = request.form.get('physical_activity')
    stress_level = request.form.get('stress_level')
    BMI_Category = request.form.get('BMI_Category')
    heart_rate = request.form.get('heart_rate')
    daily_steps = request.form.get('daily_steps')
    Sleep_Disorder = request.form.get('Sleep_Disorder')
    systolic_bp = request.form.get('systolic_bp')
    diastolic_bp = request.form.get('Diastolic_BP')

    # 2. Pre-processing & Encoding
    gender_val = 1 if gender == "Male" else 0
    
    # --- NO IF STATEMENT NEEDED NOW ---
    # Because you re-ran model.py, the encoder now recognizes "None"
    
    encoded_occupation = le1_Occupation.transform([occupation])[0]
    encoded_sleep_disorder = le2_sleep.transform([Sleep_Disorder])[0]
    
    bmi_map = {'Normal': 0, 'Overweight': 1, 'Obese': 2}
    encoded_bmi = bmi_map.get(BMI_Category, 0)

    # 3. Create DataFrame
    new_data = {
        'Gender': [float(gender_val)],
        'Age': [float(age)],
        'Occupation': [float(encoded_occupation)],
        'Sleep_Duration': [float(sleep_duration)],
        'Physical_Activity_Level': [float(physical_activity)],
        'Stress_Level': [float(stress_level)],
        'BMI_Category': [float(encoded_bmi)],
        'Heart_Rate': [float(heart_rate)],
        'Daily_Steps': [float(daily_steps)],
        'Sleep_Disorder': [float(encoded_sleep_disorder)],
        'Systolic_BP': [float(systolic_bp)],
        'Diastolic_BP': [float(diastolic_bp)]
    }

    new_data_df = pd.DataFrame(new_data)

    # 4. Scaling and Prediction
    scaled_data = scaler.transform(new_data_df)
    prediction = model.predict(scaled_data)[0]

    final_score = round(float(prediction), 1)

    return render_template('index.html', prediction_text=f"Predicted Sleep Quality: {final_score}/10")

print("My Encoder knows these labels:", le2_sleep.classes_)

if __name__ == '__main__':
    app.run(debug=True)