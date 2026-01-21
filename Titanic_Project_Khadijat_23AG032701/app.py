from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model
model = joblib.load('model/titanic_survival_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get values from form
    pclass = int(request.form['Pclass'])
    sex = int(request.form['Sex']) # 1 for Male, 0 for Female
    age = float(request.form['Age'])
    sibsp = int(request.form['SibSp'])
    fare = float(request.form['Fare'])

    # Prepare data for prediction
    input_data = pd.DataFrame([[pclass, sex, age, sibsp, fare]], 
                              columns=['Pclass', 'Sex', 'Age', 'SibSp', 'Fare'])
    
    prediction = model.predict(input_data)[0]
    result = "Survived" if prediction == 1 else "Did Not Survive"
    
    return render_template('index.html', prediction_text=f'Prediction: {result}')

if __name__ == "__main__":
    app.run(debug=True)
    