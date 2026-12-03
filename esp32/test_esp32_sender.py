import random
import time
import requests

URL = "http://127.0.0.1:8000/api/iot/telemetry"
HEADERS = {"X-Device-Key": "crystal_esp32_dev_key_2026"}

print("Sending live telemetry every 2 seconds. Press Ctrl+C to stop...")
while True:
    v = round(random.uniform(3.65, 3.95), 3)
    i = round(random.uniform(-1.4, -0.5), 3)
    t = round(random.uniform(28.0, 34.0), 2)
    payload = {
        "device_id": "ESP32_BAT_01",
        "voltage": v,
        "current": i,
        "temperature": t,
        "soc": 78.5,
        "soh": 96.0,
    }
    try:
        r = requests.post(URL, json=payload, headers=HEADERS, timeout=3)
        print("Sent:", payload, "-> Status:", r.status_code)
    except Exception as e:
        print("Failed to send:", e)
    time.sleep(2)