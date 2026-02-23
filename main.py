from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import numpy as np
import pickle

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

model = pickle.load(open("model.pkl", "rb"))
ms = pickle.load(open("minmaxscaler.pkl", "rb"))

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "result": None}
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    Nitrogen: float = Form(...),
    Phosphorus: float = Form(...),
    Potassium: float = Form(...),
    Temperature: float = Form(...),
    Humidity: float = Form(...),
    Ph: float = Form(...),
    Rainfall: float = Form(...)
):
    try:
        features = np.array([[Nitrogen, Phosphorus, Potassium,
                              Temperature, Humidity, Ph, Rainfall]])

        scaled_features = ms.transform(features)
        prediction = model.predict(scaled_features)

        crop_dict = {
            1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut",
            6: "Papaya", 7: "Orange", 8: "Apple", 9: "Muskmelon",
            10: "Watermelon", 11: "Grapes", 12: "Mango", 13: "Banana",
            14: "Pomegranate", 15: "Lentil", 16: "Blackgram",
            17: "Mungbean", 18: "Mothbeans", 19: "Pigeonpeas",
            20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"
        }

        if prediction[0] in crop_dict:
            crop = crop_dict[prediction[0]]
            result = f"{crop} is the best crop to be cultivated right there"
        else:
            result = "Sorry, could not determine the best crop."

        return templates.TemplateResponse(
            "index.html",
            {"request": request, "result": result}
        )

    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "result": f"Error: {str(e)}"}
        )