import os
import time
import json
import base64
import threading
from io import BytesIO
from typing import List, Optional
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import requests
from PIL import Image
from dotenv import load_dotenv
import numpy as np
import cv2

load_dotenv()

# ---------- CONFIG (set as env vars) ----------
# Get from environment or use defaults
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY","AIzaSyD0goJsl41LozGZCpMDDQy9nrkHIxUm2GM")
GEMINI_API_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"

# Fixed: Remove spaces from API key and use proper URL format
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "f67d6f88b4902446a4dd653f4f2c36db")
WEATHER_API_BASE_URL = "https://api.openweathermap.org/data/2.5/weather"

POLL_INTERVAL = float(os.getenv("POLL_INTERVAL", "30"))  # seconds

# Optional: list of public webcam snapshot URLs (set via env: CAM_URLS separated by commas)
# Example webcam URLs (replace with actual working webcam URLs)
DEFAULT_CAM_URLS = [
    "https://cdn.tegna-media.com/kusa/weather/current.jpg",
    "https://wxyzwebcams.sinclairstoryline.com/wxyzwebcams/downtown.jpg",
    "https://www.hazecam.net/images/current/newhaven.jpg"
]
CAM_URLS = os.getenv("CAM_URLS", ",".join(DEFAULT_CAM_URLS) if DEFAULT_CAM_URLS else "")
CAMERA_URLS = [u.strip() for u in CAM_URLS.split(",") if u.strip()]

# Small in-memory store for recent values (MVP)
STATE = {
    "last_weather": None,
    "last_cameras": {},  # url -> {ts, cloud_frac, rain_score, thumbnail_base64}
    "last_analysis": None  # result from Gemini
}

app = FastAPI()

# Create static directory if it doesn't exist
os.makedirs("static", exist_ok=True)

# --------------- IMAGE UTILITIES ---------------
def fetch_jpeg(url, timeout=8):
    """Fetch JPEG image from URL with improved error handling"""
    try:
        r = requests.get(url, timeout=timeout, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        r.raise_for_status()
        
        # Verify content type is image
        content_type = r.headers.get('content-type', '')
        if not content_type.startswith('image/'):
            print(f"Warning: URL {url} returned non-image content type: {content_type}")
            return None
            
        img = Image.open(BytesIO(r.content))
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        return img
        
    except requests.exceptions.RequestException as e:
        print(f"Network error fetching {url}: {e}")
        return None
    except PIL.UnidentifiedImageError as e:
        print(f"Invalid image format from {url}: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error fetching {url}: {e}")
        return None

def pil_to_cv2(img_pil):
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def encode_thumbnail_base64(img_pil, max_side=320):
    img_copy = img_pil.copy()
    img_copy.thumbnail((max_side, max_side))
    buf = BytesIO()
    img_copy.save(buf, format="JPEG", quality=70)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + b64

# Simple sky mask - crude: top half as sky (replace with segmentation for prod)
def sky_mask_cv2(frame_bgr):
    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[:h // 2, :] = 1
    return mask

# ELIFAN-like R/B ratio cloud fraction (baseline)
def simple_cloud_fraction_cv2(frame_bgr):
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) + 1e-6
    R = img[:, :, 0]
    B = img[:, :, 2]
    rb = R / B
    mask = sky_mask_cv2(frame_bgr)
    thr = 1.1  # tune per camera
    cloud_pix = ((rb > thr) & (mask == 1)).astype(np.uint8)
    frac = cloud_pix.sum() / (mask.sum() + 1e-9)
    return float(frac)

# Temporal rain detector stateful object
class RainDetector:
    def __init__(self):
        self.prev_gray = None

    def score(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0
        diff = cv2.absdiff(gray, self.prev_gray)
        self.prev_gray = gray
        motion_score = (diff > 30).sum() / diff.size
        return float(motion_score)

# one detector per camera
RAIN_DETECTORS = {}

# --------------- WEATHER UTILITIES ---------------
def fetch_weather_for_location(lat: float, lon: float):
    """Fixed weather fetching with proper API call"""
    params = {
        "lat": lat, 
        "lon": lon, 
        "appid": WEATHER_API_KEY,
        "units": "metric"  # Get temperature in Celsius
    }
    try:
        r = requests.get(WEATHER_API_BASE_URL, params=params, timeout=8)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"fetch_weather error: {e}")
        # Return mock data for testing if API fails
        return {
            "main": {"temp": 25, "humidity": 70},
            "weather": [{"main": "Clear", "description": "clear sky"}],
            "name": "Unknown Location",
            "cod": 200
        }

# --------------- GEMINI INTEGRATION ---------------
def call_gemini(prompt: str, max_tokens=512):
    """
    Updated wrapper for calling Gemini API with correct request format
    """
    if not GEMINI_API_KEY:
        print("No GEMINI_API_KEY configured.")
        return {"error": "no_gemini_key", "text": "API key not configured"}

    headers = {
        "Content-Type": "application/json",
    }
    
    # Properly formatted Gemini request
    payload = {
        "contents": [{
            "parts": [{
                "text": f"""Please analyze this weather and camera data and return a JSON response with the following structure:
                {{
                    "location": "string",
                    "timestamp_utc": "ISO8601 string",
                    "precipitation_probability": 0.0 to 1.0,
                    "likely_conditions": "one of: clear, partly_cloudy, cloudy, light_rain, heavy_rain, fog, snow, unknown",
                    "confidence": 0.0 to 1.0,
                    "notes": "brief observation (max 40 words)"
                }}
                
                Data to analyze:
                {prompt}
                
                Return ONLY the JSON object, no additional text."""
            }]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": max_tokens
        }
    }
    
    url = f"{GEMINI_API_ENDPOINT}?key={GEMINI_API_KEY}"
    
    try:
        r = requests.post(url, json=payload, headers=headers, timeout=20)
        r.raise_for_status()
        response = r.json()
        
        # Extract the text from Gemini's response
        if "candidates" in response and response["candidates"]:
            text = response["candidates"][0]["content"]["parts"][0]["text"]
            # Clean up the text and parse JSON
            text = text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.endswith("```"):
                text = text[:-3]
            try:
                return json.loads(text.strip())
            except json.JSONDecodeError:
                return {"text": text, "parse_error": True}
        return {"error": "no_response"}
    except requests.exceptions.RequestException as e:
        print(f"call_gemini network error: {e}")
        # Return a mock response for testing
        return {
            "location": "Unknown",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "precipitation_probability": 0.1,
            "likely_conditions": "partly_cloudy",
            "confidence": 0.5,
            "notes": "Analysis unavailable - using default values"
        }
    except Exception as e:
        print(f"call_gemini error: {e}")
        return {"error": "call_failed", "detail": str(e)}

def build_gemini_prompt(weather_json, camera_summaries):
    """Build a structured prompt for Gemini"""
    prompt_data = {
        "weather_observation": weather_json,
        "camera_signals": camera_summaries,
        "analysis_time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    }
    return json.dumps(prompt_data, indent=2)

# --------------- POLLING LOOP ---------------
def background_poll_loop(lat=0.0, lon=0.0):
    while True:
        try:
            print(f"Polling weather and cameras at {time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # 1) fetch weather
            weather = fetch_weather_for_location(lat, lon)
            STATE["last_weather"] = {"ts": time.time(), "data": weather}

            # 2) fetch cameras with error handling
            cam_summaries = []
            for url in CAMERA_URLS:
                try:
                    img_pil = fetch_jpeg(url)
                    if img_pil is None:
                        print(f"Failed to fetch image from {url}")
                        continue
                        
                    thumb_b64 = encode_thumbnail_base64(img_pil)
                    frame = pil_to_cv2(img_pil)
                    cf = simple_cloud_fraction_cv2(frame)
                    det = RAIN_DETECTORS.setdefault(url, RainDetector())
                    rain_score = det.score(frame)
                    
                    STATE["last_cameras"][url] = {
                        "ts": time.time(),
                        "cloud_fraction": cf,
                        "rain_score": rain_score,
                        "thumbnail": thumb_b64,
                        "status": "ok"
                    }
                    
                    cam_summaries.append({
                        "url": url,
                        "cloud_fraction": cf,
                        "rain_score": rain_score,
                        "status": "ok"
                    })
                    
                except Exception as e:
                    print(f"Error processing camera {url}: {e}")
                    STATE["last_cameras"][url] = {
                        "ts": time.time(),
                        "status": "error",
                        "error": str(e)
                    }

            # 3) fuse with Gemini
            if weather or cam_summaries:
                prompt = build_gemini_prompt(weather, cam_summaries)
                gemini_resp = call_gemini(prompt)
                STATE["last_analysis"] = {"ts": time.time(), "resp": gemini_resp}
            
            print(f"Analysis complete: {STATE.get('last_analysis', {}).get('resp', {})}")

        except Exception as e:
            print(f"Background loop error: {e}")
            import traceback
            traceback.print_exc()

        time.sleep(POLL_INTERVAL)

# Start background thread with a default location
DEFAULT_LAT = float(os.getenv("DEFAULT_LAT", "19.075989"))  # Mumbai
DEFAULT_LON = float(os.getenv("DEFAULT_LON", "72.877392"))

# Start the background thread
thread = threading.Thread(target=background_poll_loop, args=(DEFAULT_LAT, DEFAULT_LON), daemon=True)
thread.start()

# --------------- FASTAPI ENDPOINTS ---------------
@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the index.html file"""
    index_path = "index.html"
    if os.path.exists(index_path):
        return FileResponse(index_path)
    else:
        # Return inline HTML if file doesn't exist
        return HTMLResponse(content=get_default_html())

@app.get("/api/state")
def get_state():
    """Return consolidated state for frontend"""
    return JSONResponse(STATE)

@app.post("/api/analyze_now")
def analyze_now():
    """Immediate on-demand analysis"""
    try:
        weather = fetch_weather_for_location(DEFAULT_LAT, DEFAULT_LON)
        cam_summaries = []
        
        for url in CAMERA_URLS:
            img_pil = fetch_jpeg(url)
            if img_pil is None:
                continue
            frame = pil_to_cv2(img_pil)
            cf = simple_cloud_fraction_cv2(frame)
            det = RAIN_DETECTORS.setdefault(url, RainDetector())
            rain_score = det.score(frame)
            cam_summaries.append({"url": url, "cloud_fraction": cf, "rain_score": rain_score})

        prompt = build_gemini_prompt(weather, cam_summaries)
        gemini_resp = call_gemini(prompt)
        
        STATE["last_weather"] = {"ts": time.time(), "data": weather}
        STATE["last_analysis"] = {"ts": time.time(), "resp": gemini_resp}
        
        return JSONResponse({"status": "ok", "analysis": gemini_resp})
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)})

@app.get("/health")
def health():
    """Health check endpoint"""
    return {"status": "ok", "timestamp": time.time()}

def get_default_html():
    """Return default HTML if index.html is not found"""
    return 

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

