from fastapi import FastAPI
from backend.api.upload import router

app = FastAPI(title="Dudify <> Labeling Tool", version="1.0.0")

app.include_router(router)
@app.get("/")
def root():
    return {"status": "running"}