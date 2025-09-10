from django.shortcuts import render
import joblib
import os

# Load the trained pipeline once when server starts
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "fake_news_pipeline.pkl")

# Load model
model = joblib.load(MODEL_PATH)

def index(request):
    prediction = None
    probability = None

    if request.method == "POST":
        news = request.POST.get("news")
        if news:
            # Predict label (0 = Fake, 1 = Real for example)
            result = model.predict([news])[0]

            # Try to get probability if model supports it
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba([news])[0]
                confidence = max(proba) * 100
                probability = round(confidence, 2)
            else:
                probability = None

            prediction = "FAKE" if result == 0 else "REAL"

    return render(request, "index.html", {
        "prediction": prediction,
        "probability": probability
    })
