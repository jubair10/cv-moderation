# main.py
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from src.violence_detector import ViolenceModel
from src.nude_detector import NudeModel
from PIL import Image
from pydantic import BaseModel
from typing import List
import io
from src.ai_image_detector import AIImageDetector
from src.utils import load_image


app = FastAPI(title="Guardian AI - CV API")

# Initialize models (load once)
violence_model = ViolenceModel()
nude_model = NudeModel()
ai_image_detector = AIImageDetector()

class ImageRequest(BaseModel):
    images: List[str]

@app.post("/detect/violence")
async def detect_violence(data: ImageRequest):
    try:
        images_paths = data.images
        results = violence_model.detect_with_reason(images_paths)
        return JSONResponse(content={"status": "success", "results": results})
    except Exception as e:
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)


@app.post("/detect/nudity")
async def detect_nude(data: ImageRequest):
    try:
        images = data.images
        results = nude_model.detect_with_reasons(images)
        return JSONResponse(content={"status": "success", "results": results})
    except Exception as e:
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)


@app.post("/detect/ai-image-detection")
async def detect_ai(data: ImageRequest):
    try:
        images_paths = data.images
        results = ai_image_detector.predict(images_paths)    
        return JSONResponse(content={"status": "success", "results": results})
    except Exception as e:
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)



if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
