
from fastapi import FastAPI

from backend.api.upload import router as upload_router
from backend.api.predict import router as predict_router
from backend.api.sam import router as sam_router
from backend.api.layoutlm import router as layoutlm_router
from backend.api.storage import router as storage_router
from backend.api.active_learning import router as active_learning_router

app = FastAPI(title="ML Pro - Data Labeling Pipeline")

app.include_router(upload_router)
app.include_router(predict_router)
app.include_router(sam_router)
app.include_router(layoutlm_router)
app.include_router(storage_router)
app.include_router(active_learning_router)


@app.get("/")
def root():
    return {"status": "ML Pro API is running"}
