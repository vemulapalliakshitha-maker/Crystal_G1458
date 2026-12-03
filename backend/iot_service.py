import os
from datetime import datetime, timedelta
from typing import Literal
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from db import get_db
from models import IoTTelemetry, IoTAlert

router = APIRouter(prefix="/api/iot", tags=["IoT Battery Monitor"])

CONNECTION_TIMEOUT_SECONDS = 10
IOT_DEVICE_KEY = os.getenv("IOT_DEVICE_KEY", "crystal_esp32_dev_key_2026")


def verify_device_key(x_device_key: str | None = Header(default=None)) -> None:
    if not x_device_key or x_device_key != IOT_DEVICE_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Device-Key header")


class TelemetryIn(BaseModel):
    device_id: str = "ESP32_BAT_01"
    voltage: float
    current: float
    temperature: float
    soc: float
    soh: float
    power: float | None = None
    current_status: Literal["Charging", "Discharging", "Idle"] | None = None
    remaining_time_min: float | None = None
    battery_status: Literal["Normal", "Abnormal"] | None = None


def evaluate_health_and_alerts(data: TelemetryIn, db: Session) -> str:
    alerts = []
    if data.temperature > 45.0:
        alerts.append((
            "High Temperature",
            "critical",
            f"Battery temperature {data.temperature:.1f}°C exceeds 45°C limit.",
            data.temperature,
        ))
    if data.voltage > 4.25:
        alerts.append((
            "Overvoltage",
            "critical",
            f"Cell voltage {data.voltage:.2f} V exceeds 4.25 V maximum.",
            data.voltage,
        ))
    elif data.voltage < 3.00:
        alerts.append((
            "Undervoltage",
            "warning",
            f"Cell voltage {data.voltage:.2f} V dropped below 3.00 V.",
            data.voltage,
        ))
    if abs(data.current) > 2.5:
        alerts.append((
            "Overcurrent",
            "critical",
            f"Current {data.current:.2f} A exceeds 2.5 A safety threshold.",
            data.current,
        ))
    if data.soh < 80.0:
        alerts.append((
            "Low State of Health",
            "warning",
            f"Battery SoH degraded to {data.soh:.1f}%.",
            data.soh,
        ))

    for a_type, sev, msg, val in alerts:
        db.add(IoTAlert(
            device_id=data.device_id,
            alert_type=a_type,
            severity=sev,
            message=msg,
            metric_value=val,
        ))

    if data.battery_status:
        return data.battery_status
    return "Abnormal" if alerts else "Normal"


@router.post("/telemetry", dependencies=[Depends(verify_device_key)])
def ingest_telemetry(payload: TelemetryIn, db: Session = Depends(get_db)):
    power_w = payload.power if payload.power is not None else round(payload.voltage * abs(payload.current), 3)
    if payload.current_status:
        c_status = payload.current_status
    elif payload.current > 0.05:
        c_status = "Charging"
    elif payload.current < -0.05:
        c_status = "Discharging"
    else:
        c_status = "Idle"

    rem_min = payload.remaining_time_min if payload.remaining_time_min is not None else round(max(0.0, (payload.soc / 100.0) * 180.0), 1)
    b_status = evaluate_health_and_alerts(payload, db)

    row = IoTTelemetry(
        device_id=payload.device_id,
        battery_status=b_status,
        voltage=round(payload.voltage, 3),
        current=round(payload.current, 3),
        temperature=round(payload.temperature, 2),
        soc=round(payload.soc, 1),
        soh=round(payload.soh, 1),
        power=round(power_w, 3),
        current_status=c_status,
        remaining_time_min=rem_min,
    )
    db.add(row)
    db.commit()
    return {"status": "ok", "battery_status": b_status}


@router.get("/status")
def get_iot_status(db: Session = Depends(get_db)):
    latest = db.query(IoTTelemetry).order_by(IoTTelemetry.recorded_at.desc()).first()
    now = datetime.utcnow()
    if not latest or (now - latest.recorded_at) > timedelta(seconds=CONNECTION_TIMEOUT_SECONDS):
        return {
            "connected": False,
            "message": "Device Not Connected",
            "latest": None,
            "series": [],
            "alerts": [],
        }

    recent = (
        db.query(IoTTelemetry)
        .filter(IoTTelemetry.device_id == latest.device_id)
        .order_by(IoTTelemetry.recorded_at.desc())
        .limit(30)
        .all()
    )
    recent.reverse()

    alerts = (
        db.query(IoTAlert)
        .filter(IoTAlert.device_id == latest.device_id)
        .order_by(IoTAlert.created_at.desc())
        .limit(10)
        .all()
    )

    return {
        "connected": True,
        "message": "Device Connected",
        "latest": {
            "device_id": latest.device_id,
            "battery_status": latest.battery_status,
            "voltage": latest.voltage,
            "current": latest.current,
            "temperature": latest.temperature,
            "soc": latest.soc,
            "soh": latest.soh,
            "power": latest.power,
            "current_status": latest.current_status,
            "remaining_time_min": latest.remaining_time_min,
            "recorded_at": latest.recorded_at.isoformat(),
        },
        "series": [
            {
                "index": idx + 1,
                "voltage": r.voltage,
                "current": r.current,
                "temperature": r.temperature,
                "recorded_at": r.recorded_at.isoformat(),
            }
            for idx, r in enumerate(recent)
        ],
        "alerts": [
            {
                "id": a.id,
                "alert_type": a.alert_type,
                "severity": a.severity,
                "message": a.message,
                "created_at": a.created_at.isoformat(),
            }
            for a in alerts
        ],
    }

# --- Append to bottom of backend/iot_service.py ---
from auth import get_current_user


class SimulatedTickIn(BaseModel):
    device_id: str = "ESP32_WOKWI_TWIN"
    voltage: float
    current: float
    temperature: float
    soc: float
    soh: float
    load_on: bool = True


@router.post("/simulate/tick")
def simulate_telemetry_tick(
    sim: SimulatedTickIn,
    db: Session = Depends(get_db),
    _user=Depends(get_current_user),
):
    payload = TelemetryIn(
        device_id=sim.device_id,
        voltage=max(0.0, min(6.0, sim.voltage)),
        current=max(-5.0, min(5.0, sim.current)),
        temperature=max(-20.0, min(120.0, sim.temperature)),
        soc=max(0.0, min(100.0, sim.soc)),
        soh=max(0.0, min(100.0, sim.soh)),
    )
    return ingest_telemetry(payload, db)