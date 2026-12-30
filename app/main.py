from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
BASE=Path(__file__).parent
app=FastAPI(title="ZynSign",version="1.0.0")
app.mount("/static",StaticFiles(directory=BASE/"static"),name="static")
@app.get("/health")
def health(): return {"status":"ok","app":"ZynSign"}
@app.get("/")
def home(): return FileResponse(BASE/"static"/"index.html")
