import os
import re
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(
    title="ZackMed Voice-First Pharmacy API",
    version="1.0.0",
    description="Voice-first medicine discovery, local pharmacy stock scan, and order flow.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_key_status(env_name: str) -> str:
    raw = os.getenv(env_name, "").strip()
    if not raw or raw.lower() in {"key not set", "your_key_here", "changeme", "none", "null"}:
        return "key not set"
    return "configured"


# Local catalog & pharmacy inventory (mock data for offline/zero-key Round 2 evaluation)
MEDICINE_CATALOG = {
    "montek lc": {
        "canonical_name": "Montek LC Tablet",
        "composition": "Montelukast 10mg + Levocetirizine 5mg",
        "unit": "strip",
        "tablets_per_strip": 15,
        "aliases": ["montek lc", "montek lc tablet", "montek", "montair lc"],
    },
    "dolo 650": {
        "canonical_name": "Dolo 650 Tablet",
        "composition": "Paracetamol 650mg",
        "unit": "strip",
        "tablets_per_strip": 15,
        "aliases": ["dolo 650", "dolo", "paracetamol 650"],
    },
    "azithral 500": {
        "canonical_name": "Azithral 500 Tablet",
        "composition": "Azithromycin 500mg",
        "unit": "strip",
        "tablets_per_strip": 5,
        "aliases": ["azithral 500", "azithral", "azithromycin 500"],
    },
}

LOCAL_PHARMACIES = [
    {
        "pharmacy_id": "PHM-BLR-01",
        "name": "GreenCross Medicals",
        "area": "Indiranagar, Bengaluru",
        "distance_km": 0.9,
        "eta_minutes": 18,
        "open_now": True,
        "stock": {
            "montek lc": {"available_strips": 12, "price_per_strip_inr": 218.0},
            "dolo 650": {"available_strips": 40, "price_per_strip_inr": 34.0},
        },
    },
    {
        "pharmacy_id": "PHM-BLR-02",
        "name": "Sanjeevani 24x7 Pharmacy",
        "area": "Indiranagar 100ft Road, Bengaluru",
        "distance_km": 1.6,
        "eta_minutes": 24,
        "open_now": True,
        "stock": {
            "montek lc": {"available_strips": 6, "price_per_strip_inr": 210.0},
            "azithral 500": {"available_strips": 9, "price_per_strip_inr": 132.0},
        },
    },
    {
        "pharmacy_id": "PHM-BLR-03",
        "name": "Arogya Care Chemist",
        "area": "Domlur, Bengaluru",
        "distance_km": 3.4,
        "eta_minutes": 35,
        "open_now": True,
        "stock": {
            "montek lc": {"available_strips": 20, "price_per_strip_inr": 225.0},
            "dolo 650": {"available_strips": 25, "price_per_strip_inr": 32.0},
        },
    },
    {
        "pharmacy_id": "PHM-BLR-04",
        "name": "LifeLine Pharmacy",
        "area": "Whitefield, Bengaluru",
        "distance_km": 11.2,
        "eta_minutes": 55,
        "open_now": True,
        "stock": {
            "montek lc": {"available_strips": 15, "price_per_strip_inr": 215.0},
        },
    },
]

ORDERS_STORE: dict = {}


class VoiceFlowRequest(BaseModel):
    transcript: str = Field(..., min_length=1, examples=["Hey Zack, I need 1 strip of Montek LC Tablet"])
    area: Optional[str] = Field(default=None)
    radius_km: Optional[float] = Field(default=None, gt=0)


class PharmacyMatch(BaseModel):
    pharmacy_id: str
    name: str
    area: str
    distance_km: float
    eta_minutes: int
    available_strips: int
    price_per_strip_inr: float
    total_price_inr: float


class VoiceFlowResponse(BaseModel):
    wake_word_detected: bool
    spoken_transcript: str
    detected_medicine: Optional[str]
    quantity_strips: int
    scanned_location: str
    radius_km: float
    matches: List[PharmacyMatch]
    voice_reply: str
    next_action: str
    integration_status: dict


class ConfirmOrderRequest(BaseModel):
    medicine_key: str = Field(default="montek lc")
    quantity_strips: int = Field(default=1, ge=1)
    pharmacy_id: Optional[str] = Field(default=None)
    area: Optional[str] = Field(default=None)
    confirm_spoken: bool = Field(default=True)


def get_integration_status() -> dict:
    return {
        "stt_api": get_key_status("STT_API_KEY"),
        "tts_api": get_key_status("TTS_API_KEY"),
        "llm_api": get_key_status("LLM_API_KEY"),
        "pharmacy_api": get_key_status("PHARMACY_API_KEY"),
    }


def parse_voice_intent(transcript: str) -> tuple[bool, Optional[str], int]:
    cleaned = transcript.strip()
    lower = cleaned.lower()

    wake_detected = bool(re.search(r"\b(hey\s+zack|hi\s+zack|zack)\b", lower))

    # Strip wake word prefix if spoken together ("Hey Zack, I need...")
    command_part = re.sub(r"^\s*(hey|hi|ok|okay)?\s*,?\s*zack[,:\s-]*", "", lower).strip()

    # Extract quantity of strips (defaults to 1 strip)
    qty_match = re.search(r"\b(\d+)\s*(?:strip|strips|pack|packs)\b", command_part)
    if not qty_match:
        qty_match = re.search(r"\b(?:need|want|order|buy)\s+(\d+)\b", command_part)
    quantity_strips = int(qty_match.group(1)) if qty_match else 1
    quantity_strips = max(1, min(quantity_strips, 20))

    # Match medicine name/alias
    detected_key: Optional[str] = None
    for med_key, med_info in MEDICINE_CATALOG.items():
        for alias in med_info["aliases"]:
            if alias in command_part or alias in lower:
                detected_key = med_key
                break
        if detected_key:
            break

    return wake_detected, detected_key, quantity_strips


def scan_pharmacies(med_key: str, quantity_strips: int, radius_km: float) -> List[PharmacyMatch]:
    matches: List[PharmacyMatch] = []
    for pharmacy in LOCAL_PHARMACIES:
        if not pharmacy["open_now"]:
            continue
        if pharmacy["distance_km"] > radius_km:
            continue
        stock_item = pharmacy["stock"].get(med_key)
        if stock_item and stock_item["available_strips"] >= quantity_strips:
            total = round(stock_item["price_per_strip_inr"] * quantity_strips, 2)
            matches.append(
                PharmacyMatch(
                    pharmacy_id=pharmacy["pharmacy_id"],
                    name=pharmacy["name"],
                    area=pharmacy["area"],
                    distance_km=pharmacy["distance_km"],
                    eta_minutes=pharmacy["eta_minutes"],
                    available_strips=stock_item["available_strips"],
                    price_per_strip_inr=stock_item["price_per_strip_inr"],
                    total_price_inr=total,
                )
            )
    matches.sort(key=lambda m: (m.distance_km, m.price_per_strip_inr))
    return matches


@app.get("/")
def root():
    default_area = os.getenv("DEFAULT_AREA", "Indiranagar")
    default_city = os.getenv("DEFAULT_CITY", "Bengaluru")
    return {
        "product": "ZackMed",
        "mode": "voice-first-prototype",
        "default_location": f"{default_area}, {default_city}",
        "integrations": get_integration_status(),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "zackmed-backend",
        "integrations": get_integration_status(),
    }


@app.post("/api/voice-flow", response_model=VoiceFlowResponse)
def process_voice_flow(payload: VoiceFlowRequest):
    default_area = os.getenv("DEFAULT_AREA", "Indiranagar")
    default_city = os.getenv("DEFAULT_CITY", "Bengaluru")
    location_label = payload.area.strip() if payload.area else f"{default_area}, {default_city}"

    env_radius = float(os.getenv("DEFAULT_RADIUS_KM", "5.0"))
    radius = payload.radius_km if payload.radius_km is not None else env_radius

    wake_detected, med_key, quantity_strips = parse_voice_intent(payload.transcript)
    integrations = get_integration_status()

    if not med_key:
        return VoiceFlowResponse(
            wake_word_detected=wake_detected,
            spoken_transcript=payload.transcript,
            detected_medicine=None,
            quantity_strips=quantity_strips,
            scanned_location=location_label,
            radius_km=radius,
            matches=[],
            voice_reply=(
                "I heard you, Zack is listening. Please say the medicine name you need, "
                "for example: 'I need 1 strip of Montek LC Tablet'."
            ),
            next_action="AWAITING_MEDICINE_NAME",
            integration_status=integrations,
        )

    med_info = MEDICINE_CATALOG[med_key]
    matches = scan_pharmacies(med_key, quantity_strips, radius)

    if not matches:
        return VoiceFlowResponse(
            wake_word_detected=wake_detected,
            spoken_transcript=payload.transcript,
            detected_medicine=med_info["canonical_name"],
            quantity_strips=quantity_strips,
            scanned_location=location_label,
            radius_km=radius,
            matches=[],
            voice_reply=(
                f"I searched within {radius} km around {location_label}, but "
                f"{quantity_strips} strip(s) of {med_info['canonical_name']} is currently out of stock nearby."
            ),
            next_action="EXPAND_RADIUS_OR_RETRY",
            integration_status=integrations,
        )

    top = matches[0]
    strip_word = "strip" if quantity_strips == 1 else "strips"
    voice_reply = (
        f"Searching {location_label}: found {quantity_strips} {strip_word} of {med_info['canonical_name']} "
        f"at {top.name} ({top.distance_km} km away) for ₹{top.total_price_inr:.0f}, "
        f"estimated delivery in {top.eta_minutes} minutes. Say 'Confirm order' to place it."
    )

    return VoiceFlowResponse(
        wake_word_detected=wake_detected,
        spoken_transcript=payload.transcript,
        detected_medicine=med_info["canonical_name"],
        quantity_strips=quantity_strips,
        scanned_location=location_label,
        radius_km=radius,
        matches=matches,
        voice_reply=voice_reply,
        next_action="AWAITING_ORDER_CONFIRMATION",
        integration_status=integrations,
    )


@app.post("/api/orders/confirm")
def confirm_order(req: ConfirmOrderRequest):
    if not req.confirm_spoken:
        raise HTTPException(status_code=400, detail="Order confirmation was not received.")

    med_key = req.medicine_key.strip().lower()
    if med_key not in MEDICINE_CATALOG:
        raise HTTPException(status_code=404, detail="Medicine not found in catalog.")

    med_info = MEDICINE_CATALOG[med_key]
    default_area = os.getenv("DEFAULT_AREA", "Indiranagar")
    default_city = os.getenv("DEFAULT_CITY", "Bengaluru")
    location_label = req.area.strip() if req.area else f"{default_area}, {default_city}"

    chosen_pharmacy = None
    for p in LOCAL_PHARMACIES:
        if req.pharmacy_id and p["pharmacy_id"] == req.pharmacy_id:
            chosen_pharmacy = p
            break
    if not chosen_pharmacy:
        for p in sorted(LOCAL_PHARMACIES, key=lambda x: x["distance_km"]):
            if med_key in p["stock"] and p["stock"][med_key]["available_strips"] >= req.quantity_strips:
                chosen_pharmacy = p
                break

    if not chosen_pharmacy:
        raise HTTPException(status_code=409, detail="Requested quantity is unavailable at nearby pharmacies.")

    stock_entry = chosen_pharmacy["stock"][med_key]
    if stock_entry["available_strips"] < req.quantity_strips:
        raise HTTPException(status_code=409, detail="Insufficient stock at selected pharmacy.")

    stock_entry["available_strips"] -= req.quantity_strips
    total_inr = round(stock_entry["price_per_strip_inr"] * req.quantity_strips, 2)
    order_id = f"ZCK-{uuid.uuid4().hex[:8].upper()}"

    order_record = {
        "order_id": order_id,
        "status": "CONFIRMED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "medicine": med_info["canonical_name"],
        "quantity_strips": req.quantity_strips,
        "pharmacy_name": chosen_pharmacy["name"],
        "pharmacy_area": chosen_pharmacy["area"],
        "delivery_location": location_label,
        "eta_minutes": chosen_pharmacy["eta_minutes"],
        "total_amount_inr": total_inr,
    }
    ORDERS_STORE[order_id] = order_record

    strip_word = "strip" if req.quantity_strips == 1 else "strips"
    return {
        "order": order_record,
        "voice_reply": (
            f"Order placed! ID {order_id} for {req.quantity_strips} {strip_word} of "
            f"{med_info['canonical_name']} from {chosen_pharmacy['name']} (₹{total_inr:.0f}). "
            f"Arriving in about {chosen_pharmacy['eta_minutes']} minutes."
        ),
    }


@app.get("/api/orders/{order_id}")
def get_order(order_id: str):
    order = ORDERS_STORE.get(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found.")
    return order
