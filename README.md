# Sleep Quality Predictor

A Machine Learning Web Application that predicts a user's sleep quality based on lifestyle habits, physiological data, and daily routine.

##  Features
- **Machine Learning:** Uses a Random Forest Regressor trained on the *Sleep Health and Lifestyle Dataset*.
- **Web Interface:** A Flask-based web app where users input their daily stats.
- **Smart Processing:** Handles categorical data encoding and feature scaling automatically.

##  Project Structure
Sleep_Quality_Predictor/       <-- Main Project Folder
├── templates/                 <-- New Folder you must create
│   └── index.html             <-- Move your HTML file here
├── app.py                     <-- Your main python file
├── model.py                   <-- Your model training file
├── requirements.txt           <-- Your requirements file
├── Sleep_health_and_lifestyle_dataset.csv
└── *.pkl files                <-- All your pickle files (model.pkl, scaler.pkl, etc.)

##  Tech Stack
- Python, Flask, Scikit-Learn, Pandas, NumPy

## Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Run the app: `python app.py`