from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)
model = joblib.load("model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        data = {
            "gender": request.form["gender"],
            "race/ethnicity": request.form["race"],
            "parental level of education": request.form["parental"],
            "lunch": request.form["lunch"],
            "test preparation course": request.form["prep"],
            "reading score": int(request.form["reading"]),
            "writing score": int(request.form["writing"])
        }

        df = pd.DataFrame([data])
        prediction = round(model.predict(df)[0], 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)