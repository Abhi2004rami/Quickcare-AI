from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

app.secret_key = 'supersecretkey'

disease_model = joblib.load('disease_model.pkl')
diabetes_model = joblib.load('diabetes_model.pkl')
heart_model = joblib.load('heart_model.pkl')


def parse_input(name, cast):
    value = request.form.get(name, '').strip()
    if not value:
        raise ValueError(f"{name.replace('_', ' ').capitalize()} is required.")
    try:
        return cast(value)
    except ValueError:
        raise ValueError(f"{name.replace('_', ' ').capitalize()} must be a valid {cast.__name__}.")


def render_index(prediction=None, advice=None, error=None):
    return render_template('index.html', prediction=prediction, advice=advice, error=error)


def get_advice(result):
    advice = {
        "Fever":"Stay hydrated, get enough rest, and monitor your temperature regularly.",
        "Cold":"Drink warm fluids, take rest, and avoid cold exposure.",
        "Flu":"Take proper rest, stay hydrated, and eat nutritious food.",
        "Migraine":"Rest in a quiet place, stay hydrated, and avoid screen strain.",
        "Healthy":"Keep maintaining your healthy lifestyle!",
        "Diabetes Risk":"Maintain a balanced diet, exercise regularly, and monitor sugar levels.",
        "Heart Risk":"Maintain a healthy lifestyle, avoid stress, and consult a doctor."
    }
    return advice.get(result,"Take proper rest and consult a doctor if needed.")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict_disease', methods=['POST'])
def predict_disease():
    try:
        fever = parse_input('fever', int)
        headache = parse_input('headache', int)
        cough = parse_input('cough', int)

        result = disease_model.predict([[fever, headache, cough]])[0]
        advice = get_advice(result)
        return render_index(prediction=result, advice=advice)
    except Exception as e:
        return render_index(error=str(e))


@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():
    try:
        age = parse_input('age', int)
        glucose = parse_input('glucose', int)
        bmi = parse_input('bmi', float)

        result = diabetes_model.predict([[age, glucose, bmi]])[0]
        result_text = "Diabetes Risk" if result == 1 else "No Diabetes Risk"
        advice = get_advice(result_text if result == 1 else "Healthy")
        return render_index(prediction=result_text, advice=advice)
    except Exception as e:
        return render_index(error=str(e))


@app.route('/predict_heart', methods=['POST'])
def predict_heart():
    try:
        age = parse_input('age', int)
        bp = parse_input('bp', int)
        cholesterol = parse_input('cholesterol', int)

        result = heart_model.predict([[age, bp, cholesterol]])[0]
        result_text = "Heart Risk" if result == 1 else "No Heart Risk"
        advice = get_advice(result_text if result == 1 else "Healthy")
        return render_index(prediction=result_text, advice=advice)
    except Exception as e:
        return render_index(error=str(e))


if __name__ == '__main__':
    app.run(debug=True)