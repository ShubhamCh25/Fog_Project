import time
import json
import random
import threading
import numpy as np
import joblib
import wfdb
import requests
import paho.mqtt.client as mqtt
from pathlib import Path

# ── CONFIG ──────────────────────────────────────────────────────────────
TB_HOST       = "localhost"
MQTT_PORT     = 1884          # fog layer (TB Edge)
HTTP_PORT     = 8081          # fog layer HTTP API
POLL_INTERVAL = 10            

DEVICES = [
    {"name": "Bed_01", "token": "a7wLdve3pne91qtBMtjm"},
    {"name": "Bed_02", "token": "fscVDzr7f7GtMpWUKzhC"},
    {"name": "Bed_03", "token": "wOsP7nTptKxcH49igFdy"},
]

MODEL_DIR  = Path(__file__).parent.parent / "models"
DATA_PATH  = Path(__file__).parent.parent / "data"
PUBLISH_INTERVAL = 5
# ────────────────────────────────────────────────────────────────────────

# Shared mutable state — all beds share the same model (realistic for a ward)
current_model_version = "v1"
current_model = joblib.load(MODEL_DIR / "rf_model_v1.joblib")
model_lock = threading.Lock()
print(f"[INFO] Loaded model v1")

def check_for_ota_update(device_token, device_name):
    """Poll TB Edge shared attributes for model_version changes."""
    global current_model, current_model_version
    url = f"http://{TB_HOST}:{HTTP_PORT}/api/v1/{device_token}/attributes?sharedKeys=model_version"
    try:
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            new_version = data.get("shared", {}).get("model_version")
            if new_version and new_version != current_model_version:
                model_path = MODEL_DIR / f"rf_model_{new_version}.joblib"
                if model_path.exists():
                    new_model = joblib.load(model_path)
                    with model_lock:
                        current_model = new_model
                        current_model_version = new_version
                    print(f"\n[OTA] *** Model swapped to {new_version} on {device_name} ***\n")
                else:
                    print(f"[OTA] Version {new_version} requested but file not found: {model_path}")
    except Exception as e:
        print(f"[OTA] Poll failed for {device_name}: {e}")

def ota_polling_thread(device):
    """Background thread — polls for OTA updates independently per device."""
    while True:
        check_for_ota_update(device["token"], device["name"])
        time.sleep(POLL_INTERVAL)

def extract_features(record_path):
    try:
        record = wfdb.rdrecord(str(record_path))
        fs = record.fs
        window = int(15 * fs)
        target_leads = ['II', 'V', 'PLETH']
        sig_names = [s.strip().upper() for s in record.sig_name]
        features = []
        for lead in target_leads:
            if lead in sig_names:
                idx = sig_names.index(lead)
                seg = record.p_signal[-window:, idx]
                seg = seg[~np.isnan(seg)]
                if len(seg) < 2:
                    features.extend([0, 0, 0, 0])
                    continue
                hr   = 60.0 / (np.mean(np.diff(np.where(np.diff(np.sign(seg)))[0])) / fs) if len(seg) > fs else 70.0
                rr   = float(np.std(np.diff(np.where(np.diff(np.sign(seg)))[0]))) if len(seg) > fs else 0.0
                kurt = float(np.mean((seg - seg.mean())**4) / (seg.std()**4 + 1e-9))
                std  = float(seg.std())
                features.extend([hr, rr, kurt, std])
            else:
                features.extend([0, 0, 0, 0])
        return np.array(features[:12]).reshape(1, -1)
    except Exception as e:
        return np.random.randn(1, 12)

def get_true_label(record_path):
    try:
        header = wfdb.rdheader(str(record_path))
        comments = " ".join(header.comments).lower()
        return "true" in comments and "false" not in comments
    except:
        return random.choice([True, False])

# Collect records
records = sorted(set(p.with_suffix('') for p in DATA_PATH.glob("*.mat")))
if not records:
    print("[WARN] No .mat files — running in synthetic mode")
    records = None

# Connect MQTT clients
clients = []
for dev in DEVICES:
    c = mqtt.Client()
    c.username_pw_set(dev["token"])
    c.connect(TB_HOST, MQTT_PORT)
    c.loop_start()
    clients.append(c)
    print(f"[INFO] MQTT connected: {dev['name']}")

# Start OTA polling threads (one per device, background)
for dev in DEVICES:
    t = threading.Thread(target=ota_polling_thread, args=(dev,), daemon=True)
    t.start()
print(f"[INFO] OTA polling started — checking every {POLL_INTERVAL}s")
print("[INFO] Simulation running. Change model_version attribute in TB to trigger OTA swap.\n")

# Main publish loop
idx = 0
try:
    while True:
        for i, (dev, client) in enumerate(zip(DEVICES, clients)):
            record_path = records[(idx + i) % len(records)] if records else None
            if record_path:
                features   = extract_features(record_path)
                true_label = get_true_label(record_path)
            else:
                features   = np.random.randn(1, 12)
                true_label = random.choice([True, False])

            with model_lock:
                proba      = current_model.predict_proba(features)[0]
                pred_label = bool(current_model.predict(features)[0])
                version    = current_model_version

            confidence = float(max(proba))
            payload = {
                "alarm_label":      pred_label,
                "true_label":       true_label,
                "confidence_score": round(confidence, 3),
                "hr_bpm":           round(float(abs(features[0][0])), 1),
                "rr_variability":   round(float(abs(features[0][1])), 4),
                "kurtosis":         round(float(features[0][2]), 4),
                "signal_std":       round(float(abs(features[0][3])), 4),
                "model_version":    version,
                "correct":          pred_label == true_label,
            }
            client.publish("v1/devices/me/telemetry", json.dumps(payload))
            status  = "TRUE ALARM" if pred_label else "false alarm"
            correct = "✓" if payload["correct"] else "✗"
            print(f"[{dev['name']}] [{version}] {status} | conf={confidence:.2f} | {correct}")

        idx += 1
        time.sleep(PUBLISH_INTERVAL + random.uniform(-1, 1))

except KeyboardInterrupt:
    print("\n[INFO] Simulation stopped.")
    for c in clients:
        c.loop_stop()
        c.disconnect()