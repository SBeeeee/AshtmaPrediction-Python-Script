from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import os

app = FastAPI()


MODEL_PATH = "risk_model.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


class InputData(BaseModel):
    resp: float
    hr: float
    spo2: float
    aqi: float
    humidity: float
    family_history: int


@app.get("/")
def home():
    return {"message": "Asthma Risk API Running 🚀"}

@app.post("/predict")
def predict(data: InputData):
    try:
        # Convert to array
        input_data = np.array([[
            data.resp,
            data.hr,
            data.spo2,
            data.aqi,
            data.humidity,
            data.family_history
        ]])

        prediction = model.predict(input_data)[0]

        
        prediction = max(0, min(100, prediction))

        return {
            "risk_percent": round(float(prediction), 2),
            "status": "success"
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }



if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)