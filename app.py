"""Krishi AI (no API key): FastAPI server for the rule-based multi-agent advisor."""
from pathlib import Path
import io
import json

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError
from fastapi import File, UploadFile

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from krishi.agents import (AGENTS, agent_season_month, agent_veg, calc, coordinate_chat,
                           coordinate_diagnose, coordinate_plan, now_dhaka)
from krishi.knowledge import MONTH_BN, SOIL_TYPES, SYMPTOMS, TO_DECIMAL, VEG, VEGETABLES, SEASONS, DIS, PST

STATIC = Path(__file__).parent / "static"
MODEL_DIR = Path(__file__).parent / "model"
LABELS = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
TOMATO_NAMES = LABELS["display_names"]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
CONFIDENCE_THRESHOLD = 0.70
_ort_options = ort.SessionOptions()
_ort_options.intra_op_num_threads = 1
TOMATO_SESSION = ort.InferenceSession(str(MODEL_DIR / "tomato_leaf_model.onnx"), _ort_options, providers=["CPUExecutionProvider"])
TOMATO_INPUT_NAME = TOMATO_SESSION.get_inputs()[0].name


def preprocess_tomato_image(data: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image = image.resize((128, 128), Image.Resampling.BILINEAR).resize((112, 112), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32)[8:104, 8:104] / 255.0
    return array.transpose(2, 0, 1)[None]
# Map the tomato model's output labels to the existing, curated Krishi knowledge base.
# Some model classes do not have an exact entry in that knowledge base; those receive
# conservative general care guidance and are clearly labelled as such.
TOMATO_KNOWLEDGE_MAP = {
    "Bacterial spot": ("disease", "bacterial_leaf_spot"),
    "Early blight": ("disease", "early_blight"),
    "Late blight": ("disease", "late_blight"),
    "Leaf Mold": ("general_fungal", None),
    "Septoria leaf spot": ("disease", "leaf_spot"),
    "Spider mites": ("pest", "mite"),
    "Target Spot": ("general_fungal", None),
    "Yellow Leaf Curl Virus": ("disease", "tylcv"),
    "Mosaic virus": ("disease", "mosaic_virus"),
    "healthy": ("healthy", None),
}


def tomato_solution(label: str, confidence: float) -> dict:
    """Return practical next steps from the project's knowledge base."""
    kind, item_id = TOMATO_KNOWLEDGE_MAP.get(label, ("unknown", None))
    if kind == "healthy":
        return {
            "status": "healthy",
            "title": "সুস্থ পাতার সম্ভাবনা",
            "summary": "মডেলটি ছবিতে পরিচিত রোগের লক্ষণ শনাক্ত করেনি। তবুও পুরো গাছ ও পাতার নিচের দিক নিয়মিত পরীক্ষা করুন।",
            "immediate": ["নিয়মিত গাছ পর্যবেক্ষণ করুন।", "সুষম সার, সঠিক সেচ ও পানি নিষ্কাশন বজায় রাখুন।"],
            "prevention": ["রোগমুক্ত চারা ব্যবহার করুন।", "জমি আগাছামুক্ত রাখুন এবং গাছের মধ্যে বাতাস চলাচল নিশ্চিত করুন।"],
            "caution": "সুস্থ ফল মানে গাছ নিশ্চিতভাবে রোগমুক্ত—এমন নয়।"
        }
    if kind == "disease" and item_id in DIS:
        item = DIS[item_id]
        return {
            "status": "recommendation",
            "title": item["bn"] + " — করণীয়",
            "summary": item["desc"],
            "cause": item["cause"],
            "immediate": item["now"],
            "prevention": item["prevent"] + item["longterm"],
            "caution": "রোগের লক্ষণ মিলিয়ে AI অনুমান করেছে। নিশ্চিত রোগনির্ণয় নয়; আক্রান্ত গাছের নমুনা কৃষি কর্মকর্তাকে দেখান।"
        }
    if kind == "pest" and item_id in PST:
        item = PST[item_id]
        return {
            "status": "recommendation",
            "title": item["bn"] + " — করণীয়",
            "summary": item["damage"],
            "cause": item["life"],
            "immediate": item["mech"] + item["prevent"],
            "prevention": item["bio"] + [item["monitor"]],
            "caution": "পোকার উপস্থিতি পাতার নিচে ও জালের মতো সূক্ষ্ম চিহ্ন দেখে নিশ্চিত করুন। প্রয়োজনে কৃষি কর্মকর্তার পরামর্শ নিন।"
        }
    return {
        "status": "general_guidance",
        "title": label + " — প্রাথমিক পরিচর্যা",
        "summary": "এই মডেল শ্রেণির জন্য প্রকল্পের জ্ঞানভাণ্ডারে নির্দিষ্ট রোগভিত্তিক চিকিৎসা নথি নেই। তাই এটিকে নিশ্চিত রোগনির্ণয় হিসেবে ধরবেন না।",
        "immediate": [
            "আক্রান্ত পাতা আলাদা করে পর্যবেক্ষণ করুন; খুব বেশি আক্রান্ত পাতা গাছ থেকে সরিয়ে জমির বাইরে নষ্ট করুন।",
            "পাতা ভিজিয়ে উপর থেকে সেচ দেবেন না; গোড়ায় পানি দিন।",
            "গাছের মধ্যে বাতাস চলাচল নিশ্চিত করুন এবং জমিতে পানি জমতে দেবেন না।",
            "পাতার দাগের আকার, পাতার উপর/নিচের আস্তরণ এবং রোগ ছড়ানোর গতি দেখে লক্ষণ স্ক্যানারে মিলিয়ে নিন।"
        ],
        "prevention": [
            "রোগমুক্ত চারা ব্যবহার করুন এবং আক্রান্ত ফসলের অবশিষ্টাংশ পরিষ্কার রাখুন।",
            "একই জমিতে পরপর টমেটো চাষ না করে শস্য পর্যায় অনুসরণ করুন।"
        ],
        "caution": "Leaf Mold ও Target Spot-এর জন্য এখানে সাধারণ পরিচ্ছন্নতা ও পরিচর্যার পরামর্শ দেওয়া হয়েছে; নির্দিষ্ট ওষুধ বা মাত্রা অনুমান করে বলা হচ্ছে না। কৃষি কর্মকর্তার মাধ্যমে রোগ নিশ্চিত করুন।"
    }


app = FastAPI(title="Krishi AI", docs_url=None, redoc_url=None)


async def body(request: Request) -> dict:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@app.get("/api/meta")
async def meta():
    return {
        "agents": [{"id": k, "bn": v[0], "en": v[1]} for k, v in AGENTS.items()],
        "crops": [{"id": v["id"], "bn": v["bn"], "seasons": v["seasons"], "sow": v["sow"], "rooftop": v["rooftop"]} for v in VEGETABLES],
        "symptoms": [{"group": g, "items": [{"id": i, "bn": t} for i, t in items]} for g, items in SYMPTOMS.items()],
        "seasons": {k: v["bn"] for k, v in SEASONS.items()},
        "months": MONTH_BN,
        "units": list(TO_DECIMAL),
        "soils": list(SOIL_TYPES),
        "month_now": now_dhaka().month,
    }


@app.post("/api/chat")
async def chat(request: Request):
    q = str((await body(request)).get("q", "")).strip()[:1000]
    if not q:
        raise HTTPException(400, "empty question")
    return coordinate_chat(q)


@app.post("/api/diagnose")
async def diagnose(request: Request):
    d = await body(request)
    tags = d.get("tags") if isinstance(d.get("tags"), list) else []
    info = d.get("info") if isinstance(d.get("info"), dict) else {}
    return coordinate_diagnose(str(d.get("crop", "")), [str(t) for t in tags][:30], str(d.get("spread", "")), info)


@app.post("/api/plan")
async def plan(request: Request):
    d = await body(request)
    return coordinate_plan({k: str(v)[:300] for k, v in d.items()})


@app.post("/api/calc")
async def cost(request: Request):
    d = await body(request)
    return calc({k: str(v)[:50] for k, v in d.items()})


@app.get("/api/crop/{crop_id}")
async def crop(crop_id: str):
    if crop_id not in VEG:
        raise HTTPException(404, "unknown crop")
    return {"answer": agent_veg(crop_id), "agents": ["coord", "veg", "season", "pest", "disease"]}


@app.get("/api/month/{m}")
async def month(m: int):
    if not 1 <= m <= 12:
        raise HTTPException(404, "bad month")
    return {"answer": agent_season_month(m), "agents": ["coord", "season", "veg"]}


@app.post("/api/tomato/predict")
async def tomato_predict(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "ছবিটি খালি।")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "ছবির আকার ১০ MB-এর বেশি হতে পারবে না।")
    try:
        tensor = preprocess_tomato_image(data)
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "JPG বা PNG ফরম্যাটের একটি পরিষ্কার ছবি দিন।")
    probabilities = TOMATO_SESSION.run(None, {TOMATO_INPUT_NAME: tensor})[0][0]
    order = np.argsort(probabilities)[::-1]
    best = int(order[0])
    confidence = float(probabilities[best])
    prediction = TOMATO_NAMES[best]
    return {
        "prediction": prediction, "confidence": round(confidence, 4),
        "is_healthy": prediction == "healthy", "unsure": confidence < CONFIDENCE_THRESHOLD,
        "top3": [{"label": TOMATO_NAMES[int(i)], "confidence": round(float(probabilities[i]), 4)} for i in order[:3]],
        "solution": tomato_solution(prediction, confidence),
        "note": "এটি AI-ভিত্তিক প্রাথমিক অনুমান; নিশ্চিত সিদ্ধান্তের জন্য কৃষি কর্মকর্তার পরামর্শ নিন।",
    }


@app.get("/healthz")
async def healthz():
    return PlainTextResponse("ok")


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/", StaticFiles(directory=STATIC), name="static")
