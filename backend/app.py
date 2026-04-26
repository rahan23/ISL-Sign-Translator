from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.inference import GesturePredictor
from backend.utils import (
    SpeechEngine,
    build_dataset_asset_map,
    decode_base64_image,
    fetch_history,
    init_database,
    load_config,
    save_phrase,
    setup_logging,
    sign_svg_data_uri,
    text_to_sign_units,
    translate_text,
)


class PredictRequest(BaseModel):
    image: str
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    language: str = "en"


class TextToSignRequest(BaseModel):
    text: str
    language: str = "en"


class SpeakRequest(BaseModel):
    text: str
    language: str = "en"


class SessionFinalizeRequest(BaseModel):
    session_id: str
    phrase: str
    language: str = "en"


class SessionResetRequest(BaseModel):
    session_id: str


config = load_config()
logger = setup_logging(config)
init_database(config["database_path"])
predictor = GesturePredictor(config, logger)
speech_engine = SpeechEngine(config["tts"], logger)
library_assets = build_dataset_asset_map(config["library_dataset_dir"], predictor.labels)

app = FastAPI(title=config["app_name"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

base_dir = Path(__file__).resolve().parent.parent
frontend_dir = base_dir / config["frontend_dir"]
dataset_dir = base_dir / config["library_dataset_dir"]
app.mount("/assets", StaticFiles(directory=frontend_dir), name="assets")
if dataset_dir.exists():
    app.mount("/dataset-samples", StaticFiles(directory=dataset_dir), name="dataset-samples")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(frontend_dir / "index.html")


@app.get(f"{config['api_prefix']}/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "device": predictor.device, "checkpoint_loaded": predictor.model_meta["checkpoint_exists"], "labels": len(predictor.labels)}


@app.post(f"{config['api_prefix']}/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    try:
        frame = decode_base64_image(request.image)
        result = predictor.predict(frame=frame, session_id=request.session_id)
        result["translated_phrase"] = translate_text(result["current_phrase"], request.language)
        result["language"] = request.language
        return result
    except Exception as exc:
        logger.exception("Prediction error")
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(f"{config['api_prefix']}/text-to-sign")
def text_to_sign(request: TextToSignRequest) -> dict[str, Any]:
    translated = translate_text(request.text, request.language)
    sequence = [{"token": token, "image": library_assets.get(token, sign_svg_data_uri(token))} for token in text_to_sign_units(translated)]
    return {"input_text": request.text, "translated_text": translated, "language": request.language, "sequence": sequence}


@app.get(f"{config['api_prefix']}/library")
def library() -> dict[str, Any]:
    return {"items": [{"token": label, "image": library_assets.get(label, sign_svg_data_uri(label))} for label in predictor.labels]}


@app.post(f"{config['api_prefix']}/speak")
def speak(request: SpeakRequest) -> dict[str, Any]:
    return {"spoken": speech_engine.speak(translate_text(request.text, request.language))}


@app.post(f"{config['api_prefix']}/sessions/finalize")
def finalize_session(request: SessionFinalizeRequest) -> dict[str, Any]:
    save_phrase(config["database_path"], request.session_id, request.phrase, request.language)
    predictor.reset_session(request.session_id)
    return {"saved": True}


@app.post(f"{config['api_prefix']}/sessions/reset")
def reset_session(request: SessionResetRequest) -> dict[str, Any]:
    predictor.reset_session(request.session_id)
    return {"reset": True}


@app.get(f"{config['api_prefix']}/history")
def history(limit: int = 20) -> dict[str, Any]:
    return fetch_history(config["database_path"], limit=limit)
