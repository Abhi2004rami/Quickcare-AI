# QuickCare AI

## Fast predictions for everyday health.

QuickCare AI is a beginner-friendly machine learning web application that predicts basic health conditions using simple medical inputs. It helps users quickly assess possible diseases, diabetes risk, and heart disease risk through AI-powered prediction models and also provides positive health advice after each result.

---

## Features

### 1. Disease Prediction
Predicts possible diseases based on symptoms like:
- Fever
- Headache
- Cough

Model Used:
- Decision Tree Classifier

---

### 2. Diabetes Prediction
Predicts diabetes risk using:
- Age
- Glucose Level
- BMI

Model Used:
- Logistic Regression

Dataset:
- Pima Indians Diabetes Dataset

---

### 3. Heart Disease Prediction
Predicts heart disease risk using:
- Age
- Blood Pressure
- Cholesterol

Model Used:
- Random Forest Classifier

---

### 4. Health Advice System
After each prediction, QuickCare AI gives supportive advice such as:
- Rest recommendations
- Hydration reminders
- Doctor consultation suggestions

---

## Technologies Used

- Python
- Flask
- HTML
- CSS
- Scikit-learn
- Pandas
- Joblib

---

## Project Structure

```bash
QuickCareAI/
│
├── app.py
├── train_models.py
├── disease_model.pkl
├── diabetes_model.pkl
├── heart_model.pkl
│
├── dataset/
│   ├── disease_data.csv
│   ├── diabetes.csv
│   └── heart.csv
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
└── README.md