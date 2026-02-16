from __future__ import annotations

import base64
import os
import random
import uuid
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from openai import OpenAI
from PIL import Image, UnidentifiedImageError

from app.infer import DogCatPredictor

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.pth"
GENERATED_DIR = ROOT / "outputs" / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Cat vs Dog Demo")
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")
app.mount("/generated", StaticFiles(directory=GENERATED_DIR), name="generated")
templates = Jinja2Templates(directory=str(ROOT / "app" / "templates"))

predictor: DogCatPredictor | None = None
startup_error: str | None = None
openai_client: OpenAI | None = None

CAT_PROMPTS = [
    "A realistic photo of a cat sitting on a windowsill in morning light.",
    "A close-up photo of a playful kitten on a soft blanket.",
    "A realistic orange cat looking at the camera in a living room.",
]
DOG_PROMPTS = [
    "A realistic photo of a dog sitting in a backyard on a sunny day.",
    "A close-up photo of a golden retriever looking at the camera.",
    "A realistic photo of a black dog lying on a rug indoors.",
]


def make_context(
    request: Request,
    result: dict | None = None,
    error: str | None = None,
    generated_filename: str | None = None,
    generated_hint: str | None = None,
) -> dict:
    return {
        "request": request,
        "result": result,
        "error": error,
        "generated_filename": generated_filename,
        "generated_hint": generated_hint,
    }


@app.on_event("startup")
def startup_event() -> None:
    global predictor, startup_error, openai_client
    try:
        predictor = DogCatPredictor(MODEL_PATH)
        startup_error = None
    except Exception as exc:  # pragma: no cover
        predictor = None
        startup_error = str(exc)

    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        openai_client = OpenAI(api_key=api_key)
    else:
        openai_client = None


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        "index.html",
        make_context(request=request, error=startup_error),
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)) -> HTMLResponse:
    error: str | None = startup_error
    result = None

    if predictor is None:
        error = error or "Model is not loaded. Train a model first."
    elif not file.content_type or not file.content_type.startswith("image/"):
        error = "Please upload a valid image file."
    else:
        try:
            data = await file.read()
            image = Image.open(BytesIO(data))
            pred = predictor.predict(image)
            result = {
                "filename": file.filename,
                "label": pred["label"],
                "confidence": f"{pred['confidence'] * 100:.2f}%",
                "cat_score": f"{pred['scores'].get('cat', 0.0) * 100:.2f}%",
                "dog_score": f"{pred['scores'].get('dog', 0.0) * 100:.2f}%",
            }
        except UnidentifiedImageError:
            error = "Could not read that image. Try another file."
        except Exception as exc:  # pragma: no cover
            error = f"Inference failed: {exc}"

    return templates.TemplateResponse(
        "index.html",
        make_context(request=request, result=result, error=error),
    )


@app.post("/generate", response_class=HTMLResponse)
async def generate(request: Request) -> HTMLResponse:
    if openai_client is None:
        return templates.TemplateResponse(
            "index.html",
            make_context(
                request=request,
                error="OPENAI_API_KEY not set. Add it, then restart uvicorn.",
            ),
        )

    generated_class = random.choice(["cat", "dog"])
    prompt = random.choice(CAT_PROMPTS if generated_class == "cat" else DOG_PROMPTS)

    try:
        response = openai_client.images.generate(
            model="gpt-image-1",
            prompt=prompt,
            size="1024x1024",
        )
        if not response.data or not response.data[0].b64_json:
            raise RuntimeError("No image data returned from OpenAI.")

        image_bytes = base64.b64decode(response.data[0].b64_json)
        generated_filename = f"{generated_class}_{uuid.uuid4().hex[:12]}.png"
        image_path = GENERATED_DIR / generated_filename
        image_path.write_bytes(image_bytes)

        return templates.TemplateResponse(
            "index.html",
            make_context(
                request=request,
                generated_filename=generated_filename,
                generated_hint=f"Generated target class: {generated_class.upper()}",
            ),
        )
    except Exception as exc:  # pragma: no cover
        return templates.TemplateResponse(
            "index.html",
            make_context(request=request, error=f"Image generation failed: {exc}"),
        )


@app.post("/predict-generated", response_class=HTMLResponse)
async def predict_generated(
    request: Request, generated_filename: str = Form(...)
) -> HTMLResponse:
    error: str | None = startup_error
    result = None
    image_path = (GENERATED_DIR / generated_filename).resolve()

    if predictor is None:
        error = error or "Model is not loaded. Train a model first."
    elif image_path.parent != GENERATED_DIR.resolve() or not image_path.exists():
        error = "Generated image not found. Generate one first."
    else:
        try:
            image = Image.open(image_path)
            pred = predictor.predict(image)
            result = {
                "filename": generated_filename,
                "label": pred["label"],
                "confidence": f"{pred['confidence'] * 100:.2f}%",
                "cat_score": f"{pred['scores'].get('cat', 0.0) * 100:.2f}%",
                "dog_score": f"{pred['scores'].get('dog', 0.0) * 100:.2f}%",
            }
        except Exception as exc:  # pragma: no cover
            error = f"Inference failed: {exc}"

    return templates.TemplateResponse(
        "index.html",
        make_context(
            request=request,
            result=result,
            error=error,
            generated_filename=generated_filename if image_path.exists() else None,
        ),
    )
