from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

class ImageRequest(BaseModel):
    img_byte: str
    model: str = "ZoeDepth"
    resolution: str = "512p"

class PredictionResponse(BaseModel):
    status: str
    depth_img_base64: str

@app.post("/predict", response_model=PredictionResponse)
def predict_echo(payload: ImageRequest):
    try:
        # Echo test: return the exact byte/string received
        return PredictionResponse(
            status="echo_success",
            depth_img_base64=payload.img_byte
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Echo test failed: {str(e)}")