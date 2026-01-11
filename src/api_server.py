import io
from typing import List

import uvicorn
from PIL import Image

from predict import CaptchaRecognition
from fastapi import FastAPI, UploadFile
from pydantic import BaseModel
import dataset

app = FastAPI(debug=True)

try:
    classifier = CaptchaRecognition(num_classes=len(dataset.get_labels()))
    print(f"模型加载成功")
except Exception as e:
    print(f"⚠️ 模型加载失败: {e}")
    classifier = None


@app.get("/index")
async def index():
    return {"message": "Hello World"}


@app.post("/predict")
async def predict(file:List[UploadFile]):

    response = {}
    results = []
    for f in file:
        contents = await f.read()
        print(f.size, f.content_type, f.filename)
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        result = classifier.predict(image)
        results.append(result)
    response['data'] = results
    response['code'] = 200

    return response


if __name__ == "__main__":

    uvicorn.run("api_server:app", host="127.0.0.1", port=8001,reload=True)