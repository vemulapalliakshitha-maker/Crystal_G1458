from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Enum, Text
from db import Base

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(190), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class PSPrediction(Base):
    __tablename__ = "ps_predictions"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    input_method = Column(Enum("manual", "cif", name="input_method_enum"), nullable=False)
    working_ion = Column(String(8), nullable=False)
    charged_formula = Column(String(160), nullable=False)
    discharged_formula = Column(String(160), nullable=False)
    space_group = Column(Integer, nullable=False)
    crystal_system = Column(String(32), nullable=False)
    cif_filename = Column(String(255), nullable=True)
    predicted_voltage = Column(Float, nullable=False)
    profile_json = Column(Text, nullable=False)
    warnings_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class IoTTelemetry(Base):
    __tablename__ = "iot_telemetry"
    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(String(64), nullable=False, default="ESP32_BAT_01")
    battery_status = Column(Enum("Normal", "Abnormal", name="bat_status_enum"), nullable=False)
    voltage = Column(Float, nullable=False)
    current = Column(Float, nullable=False)
    temperature = Column(Float, nullable=False)
    soc = Column(Float, nullable=False)
    soh = Column(Float, nullable=False)
    power = Column(Float, nullable=False)
    current_status = Column(Enum("Charging", "Discharging", "Idle", name="curr_status_enum"), nullable=False)
    remaining_time_min = Column(Float, nullable=False)
    recorded_at = Column(DateTime, default=datetime.utcnow, index=True)

class IoTAlert(Base):
    __tablename__ = "iot_alerts"
    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(String(64), nullable=False, default="ESP32_BAT_01")
    alert_type = Column(String(64), nullable=False)
    severity = Column(Enum("warning", "critical", name="severity_enum"), nullable=False)
    message = Column(String(255), nullable=False)
    metric_value = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)