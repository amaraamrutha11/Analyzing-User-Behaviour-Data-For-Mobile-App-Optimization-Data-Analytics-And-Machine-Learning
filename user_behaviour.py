from flask import Flask, render_template, request, redirect, url_for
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
        # ----------- GET INPUTS -----------
        app_usage = int(request.form['app_usage'])
        screen_time = float(request.form['screen_time'])
        battery_drain = int(request.form['battery_drain'])
        num_apps = int(request.form['num_apps'])
        data_usage = int(request.form['data_usage'])

        # ----------- RANGE VALIDATION -----------
        if not (30 <= app_usage <= 600):
            return render_template(
                'detection.html',
                prediction_text="❌ App Usage must be between 30 and 600 minutes/day"
            )

        if not (1 <= screen_time <= 12):
            return render_template(
                'detection.html',
                prediction_text="❌ Screen Time must be between 1 and 12 hours/day"
            )

        if not (300 <= battery_drain <= 3000):
            return render_template(
                'detection.html',
                prediction_text="❌ Battery Drain must be between 300 and 3000 mAh/day"
            )

        if not (10 <= num_apps <= 100):
            return render_template(
                'detection.html',
                prediction_text="❌ Number of Apps must be between 10 and 100"
            )

        if not (100 <= data_usage <= 2500):
            return render_template(
                'detection.html',
                prediction_text="❌ Data Usage must be between 100 and 2500 MB/day"
            )

        # ----------- NUMERIC FEATURES -----------
        user_input = [
            app_usage,
            screen_time,
            battery_drain,
            num_apps,
            data_usage
        ]

        # ----------- DEVICE ONE-HOT ENCODING -----------
        device = request.form['device']
        device_encoding = [
            1 if device == "google" else 0,   # Google Pixel 5
            1 if device == "oneplus" else 0,  # OnePlus 9
            1 if device == "samsung" else 0,  # Samsung Galaxy S21
            1 if device == "xiaomi" else 0,   # Xiaomi Mi 11
            1 if device == "iphone" else 0    # iPhone 12
        ]

        # ----------- OS ONE-HOT ENCODING -----------
        os = request.form['os']
        os_encoding = [
            1 if os == "android" else 0,  # Android
            1 if os == "ios" else 0       # iOS
        ]

        # ----------- FINAL INPUT ARRAY -----------
        input_array = np.array(
            user_input + device_encoding + os_encoding
        ).reshape(1, -1)

        # ----------- MODEL PREDICTION -----------
        prediction = svm_model.predict(input_array)[0]

        # ----------- STORE DATA FOR DASHBOARD -----------
        user_data.append({
            "app_usage": app_usage,
            "screen_time": screen_time,
            "battery_drain": battery_drain,
            "num_apps": num_apps,
            "data_usage": data_usage,
            "prediction": user_classes[prediction]
        })

        return redirect(url_for('dashboard'))

    except Exception as e:
        return render_template(
            'detection.html',
            prediction_text=f"❌ Error occurred: {str(e)}"
        )

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html', user_data=user_data)

if __name__ == '__main__':
    app.run(debug=True)
