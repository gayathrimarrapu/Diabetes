from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load dataset
data = pd.read_csv("diabetes.csv")

X = data.drop(columns='Outcome')
y = data['Outcome']

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    input_data = [
        float(request.form['preg']),
        float(request.form['glucose']),
        float(request.form['bp']),
        float(request.form['skin']),
        float(request.form['insulin']),
        float(request.form['bmi']),
        float(request.form['dpf']),
        float(request.form['age'])
    ]

    input_df = pd.DataFrame([input_data], columns=X.columns)
    result = model.predict(input_df)

    if result[0] == 0:
        output = "Not Diabetic"
    else:
        output = "Diabetic"

    return render_template('index.html', prediction_text=output)

if __name__ == "__main__":
    app.run(debug=True)