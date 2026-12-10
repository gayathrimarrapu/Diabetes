from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load dataset
data = pd.read_csv("diabetes.csv")

# Features & target
X = data.drop(columns='Outcome')
y = data['Outcome']

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Home route
@app.route('/')
def home():
    return render_template('index.html')


# Predict route
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get values safely
            preg = request.form.get('preg')
            glucose = request.form.get('glucose')
            bp = request.form.get('bp')
            skin = request.form.get('skin')
            insulin = request.form.get('insulin')
            bmi = request.form.get('bmi')
            dpf = request.form.get('dpf')
            age = request.form.get('age')

            # Check empty fields
            if not all([preg, glucose, bp, skin, insulin, bmi, dpf, age]):
                return render_template('index.html',
                                       prediction_text="⚠️ Please fill all fields")

            # Convert to float
            input_data = [
                float(preg), float(glucose), float(bp), float(skin),
                float(insulin), float(bmi), float(dpf), float(age)
            ]

            # DataFrame (fix sklearn warning)
            input_df = pd.DataFrame([input_data], columns=X.columns)

            # Prediction
            result = model.predict(input_df)

            output = "Not Diabetic" if result[0] == 0 else "Diabetic"

            return render_template('index.html', prediction_text=output)

        except ValueError:
            return render_template('index.html',
                                   prediction_text="❌ Enter valid numbers only")

        except Exception as e:
            return render_template('index.html',
                                   prediction_text="❌ Something went wrong")

    # If GET request (user opens /predict manually)
    return render_template('index.html')


# Run app
if __name__ == "__main__":
    app.run(debug=True)