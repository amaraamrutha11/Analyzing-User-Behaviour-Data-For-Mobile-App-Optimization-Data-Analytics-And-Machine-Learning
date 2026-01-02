from flask import Flask, render_template, request, jsonify, redirect, url_for
import joblib
import numpy as np

app = Flask(__name__)

# Load SVM model
svm_model = joblib.load('svm_model.sav')

# Mapping of predictions to labels
user_classes = {
    1: "Light User - Minimal app usage, low data and battery consumption.",
    2: "Moderate User - Average app usage, moderate data and battery consumption.",
    3: "Heavy User - High app usage, high data and battery consumption.",
    4: "Gamer - High screen time, high battery drain, high data usage.",
    5: "Social Media Addict - High screen time, heavy social media usage."
}

# Store prediction data for analytics
user_data = []

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/user_behavior')
def user_behavior():
    return render_template('user_behavior.html')

@app.route('/description')
def description():
    return render_template('description.html')

@app.route('/detection', methods=['GET', 'POST'])
def detection():
    return render_template('detection.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user input
        user_input = [
            int(request.form['app_usage']),
            float(request.form['screen_time']),
            int(request.form['battery_drain']),
            int(request.form['num_apps']),
            int(request.form['data_usage']),
          
        ]

        # Handle one-hot encoding for Device Model
        device = request.form['device']
        device_encoding = [
            1 if device == "google" else 0,   # Google Pixel 5
            1 if device == "oneplus" else 0,  # OnePlus 9
            1 if device == "samsung" else 0,  # Samsung Galaxy S21
            1 if device == "xiaomi" else 0,   # Xiaomi Mi 11
            1 if device == "iphone" else 0    # iPhone 12
        ]

        # Handle one-hot encoding for OS
        os = request.form['os']
        os_encoding = [
            1 if os == "android" else 0,  # Android
            1 if os == "ios" else 0       # iOS
        ]

        # Combine all features
        input_array = np.array(user_input + device_encoding + os_encoding).reshape(1, -1)

        # Make prediction
        prediction = svm_model.predict(input_array)[0]

        # Store data for analytics
        user_data.append({
            "app_usage": user_input[0],
            "screen_time": user_input[1],
            "battery_drain": user_input[2],
            "num_apps": user_input[3],
            "data_usage": user_input[4],
            "prediction": user_classes[prediction]  # Store label instead of number
        })

        # Redirect to dashboard
        return redirect(url_for('dashboard'))

    except Exception as e:
        return render_template('detection.html', prediction_text=f"Error: {str(e)}")

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html', user_data=user_data)

if __name__ == '__main__':
    app.run()
