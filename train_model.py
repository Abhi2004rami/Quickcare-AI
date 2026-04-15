import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib

# ---------------- Disease Prediction ----------------
disease_data = pd.DataFrame({
    'fever':[1,1,0,1,0],
    'headache':[1,0,1,1,0],
    'cough':[1,1,1,0,0],
    'disease':['Flu','Cold','Migraine','Fever','Healthy']
})

X1 = disease_data[['fever','headache','cough']]
y1 = disease_data['disease']

disease_model = DecisionTreeClassifier()
disease_model.fit(X1,y1)
joblib.dump(disease_model,'disease_model.pkl')


# ---------------- Diabetes Prediction ----------------
diabetes_data = pd.DataFrame({
    'age':[25,45,50,35,40],
    'glucose':[80,150,170,120,140],
    'bmi':[22,35,32,28,30],
    'diabetes':[0,1,1,0,1]
})

X2 = diabetes_data[['age','glucose','bmi']]
y2 = diabetes_data['diabetes']

diabetes_model = LogisticRegression()
diabetes_model.fit(X2,y2)
joblib.dump(diabetes_model,'diabetes_model.pkl')


# ---------------- Heart Disease Prediction ----------------
heart_data = pd.DataFrame({
    'age':[30,50,60,45,55],
    'bp':[120,140,150,130,145],
    'cholesterol':[180,240,260,220,250],
    'heart_risk':[0,1,1,0,1]
})

X3 = heart_data[['age','bp','cholesterol']]
y3 = heart_data['heart_risk']

heart_model = RandomForestClassifier()
heart_model.fit(X3,y3)
joblib.dump(heart_model,'heart_model.pkl')

print("Models Trained Successfully!")