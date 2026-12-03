import os
import sys
import json
import math
import threading
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from pymatgen.core import Composition, Element, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from sqlalchemy.orm import Session
from tensorflow.keras.models import load_model

from db import get_db
from models import PSPrediction, User
from auth import get_current_user

ROOT_DIR = Path(__file__).resolve().parents[1]
ML_DIR = ROOT_DIR / "ml_assets"
sys.path.insert(0, str(ML_DIR / "extractor"))
from features import from_manual, crystal_system_from_group, FEATURE_NAMES

router = APIRouter(prefix="/api/ps", tags=["PS Voltage Predictor"])

TRAINED_IONS = frozenset(("Li", "Ca", "Mg", "Zn", "Al", "Y"))
EXTRAPOLATION_IONS = frozenset(("Na", "K"))
SUPPORTED_IONS = TRAINED_IONS | EXTRAPOLATION_IONS

class ModelEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.preprocessor = joblib.load(ML_DIR / "mixed_dnn_preprocessor.joblib")
        self.model = load_model(ML_DIR / "mixed_dnn.keras", compile=False)

    def predict_single(self, ion: str, charged_formula: str, discharged_formula: str, space_group: int) -> float:
        vec = from_manual(ion, charged_formula, discharged_formula, space_group)
        frame = pd.DataFrame([np.asarray(vec, dtype=np.float64)], columns=FEATURE_NAMES)
        with self.lock:
            transformed = np.asarray(self.preprocessor.transform(frame), dtype=np.float32)
            pred = np.asarray(self.model.predict(transformed, verbose=0)).reshape(-1)
        return round(float(pred[0]), 4)

engine_ml = ModelEngine()

def normalize_reaction(ion: str, charged_formula: str, discharged_formula: str):
    if ion not in SUPPORTED_IONS:
        raise HTTPException(status_code=400, detail=f"Unsupported working ion '{ion}'. Choose from {sorted(SUPPORTED_IONS)}.")
    try:
        charged = Composition(charged_formula)
        discharged = Composition(discharged_formula)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid chemical formula syntax.")

    ion_el = Element(ion)
    host_elements = sorted((set(charged.elements) | set(discharged.elements)) - {ion_el}, key=lambda e: e.symbol)
    if not host_elements:
        raise HTTPException(status_code=400, detail="Formulas must include host framework elements besides the working ion.")
    if any(charged.get_atomic_fraction(e) == 0 or discharged.get_atomic_fraction(e) == 0 for e in host_elements):
        raise HTTPException(status_code=400, detail="Charged and discharged formulas must share the same host elements.")

    ref = host_elements[0]
    scale = discharged[ref] / charged[ref]
    if any(not math.isclose(discharged[e], charged[e] * scale, rel_tol=1e-4) for e in host_elements):
        raise HTTPException(status_code=400, detail="Host element stoichiometry ratios must match between charged and discharged states.")

    x_start = round(float(charged[ion_el] * scale), 6)
    x_end = round(float(discharged[ion_el]), 6)
    if x_end - x_start <= 1e-6:
        raise HTTPException(status_code=400, detail="Discharged formula must have a higher concentration of the working ion than the charged formula.")

    host_counts = {e.symbol: float(discharged[e]) for e in host_elements}
    return x_start, x_end, host_counts

def format_formula(ion: str, x_val: float, host_counts: dict[str, float]) -> str:
    parts = []
    if x_val > 1e-6:
        parts.append(f"{ion}{int(x_val) if float(x_val).is_integer() else round(x_val, 3)}")
    for sym, cnt in host_counts.items():
        parts.append(f"{sym}{int(cnt) if float(cnt).is_integer() else round(cnt, 3)}")
    return "".join(parts)

def build_voltage_profile(ion: str, x_start: float, x_end: float, host_counts: dict[str, float], space_group: int):
    span = x_end - x_start
    if float(span).is_integer() and 2 <= int(span) <= 8:
        n_steps = int(span)
    else:
        n_steps = 5
    xs = np.linspace(x_start, x_end, n_steps + 1)
    profile = []
    for i in range(n_steps):
        x0 = round(float(xs[i]), 3)
        x1 = round(float(xs[i + 1]), 3)
        f_chg = format_formula(ion, x0, host_counts)
        f_dis = format_formula(ion, x1, host_counts)
        v_step = engine_ml.predict_single(ion, f_chg, f_dis, space_group)
        profile.append({
            "step": i + 1,
            "x_start": x0,
            "x_end": x1,
            "step_charged_formula": f_chg,
            "step_discharged_formula": f_dis,
            "voltage_v": v_step,
        })
    return profile

def build_warnings(ion: str, method: str, voltage: float) -> list[str]:
    notes = []
    if ion in EXTRAPOLATION_IONS:
        notes.append(f"{ion} is extrapolated from the Mixed-DNN training set.")
    if method == "manual":
        notes.append("Space group was manually declared.")
    if voltage < 0 or voltage > 10:
        notes.append("Predicted voltage is outside typical 0–10 V range; verify formula stoichiometry.")
    return notes

class ManualPredictRequest(BaseModel):
    working_ion: str = Field(min_length=1, max_length=2)
    charged_formula: str = Field(min_length=1, max_length=160)
    discharged_formula: str = Field(min_length=1, max_length=160)
    space_group: int = Field(ge=1, le=230)

@router.post("/predict/manual")
def predict_manual(req: ManualPredictRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    ion = req.working_ion.strip()
    x_start, x_end, host_counts = normalize_reaction(ion, req.charged_formula, req.discharged_formula)
    crystal_sys = crystal_system_from_group(req.space_group)
    avg_v = engine_ml.predict_single(ion, req.charged_formula, req.discharged_formula, req.space_group)
    profile = build_voltage_profile(ion, x_start, x_end, host_counts, req.space_group)
    warnings = build_warnings(ion, "manual", avg_v)

    record = PSPrediction(
        user_id=user.id,
        input_method="manual",
        working_ion=ion,
        charged_formula=req.charged_formula.strip(),
        discharged_formula=req.discharged_formula.strip(),
        space_group=req.space_group,
        crystal_system=crystal_sys,
        predicted_voltage=avg_v,
        profile_json=json.dumps(profile),
        warnings_json=json.dumps(warnings),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "id": record.id,
        "input_method": "manual",
        "working_ion": ion,
        "charged_formula": record.charged_formula,
        "discharged_formula": record.discharged_formula,
        "space_group": req.space_group,
        "crystal_system": crystal_sys,
        "predicted_average_voltage": avg_v,
        "voltage_profile": profile,
        "warnings": warnings,
        "created_at": record.created_at.isoformat(),
    }

@router.post("/predict/cif")
async def predict_cif(
    working_ion: Annotated[str, Form()],
    discharged_formula: Annotated[str, Form()],
    charged_cif: Annotated[UploadFile, File()],
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ion = working_ion.strip()
    if not charged_cif.filename or not charged_cif.filename.lower().endswith(".cif"):
        raise HTTPException(status_code=400, detail="Please upload a valid .cif file.")
    raw = await charged_cif.read(2_000_001)
    if not raw or len(raw) > 2_000_000:
        raise HTTPException(status_code=400, detail="CIF file must be non-empty and under 2 MB.")
    try:
        structure = Structure.from_str(raw.decode("utf-8-sig"), fmt="cif")
        sga = SpacegroupAnalyzer(structure)
        sg = int(sga.get_space_group_number())
        crystal_sys = sga.get_crystal_system()
        charged_formula = structure.composition.reduced_formula
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CIF structure: {exc}")

    x_start, x_end, host_counts = normalize_reaction(ion, charged_formula, discharged_formula)
    avg_v = engine_ml.predict_single(ion, charged_formula, discharged_formula, sg)
    profile = build_voltage_profile(ion, x_start, x_end, host_counts, sg)
    warnings = build_warnings(ion, "cif", avg_v)

    record = PSPrediction(
        user_id=user.id,
        input_method="cif",
        working_ion=ion,
        charged_formula=charged_formula,
        discharged_formula=discharged_formula.strip(),
        space_group=sg,
        crystal_system=crystal_sys,
        cif_filename=charged_cif.filename,
        predicted_voltage=avg_v,
        profile_json=json.dumps(profile),
        warnings_json=json.dumps(warnings),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "id": record.id,
        "input_method": "cif",
        "cif_filename": charged_cif.filename,
        "working_ion": ion,
        "charged_formula": charged_formula,
        "discharged_formula": record.discharged_formula,
        "space_group": sg,
        "crystal_system": crystal_sys,
        "predicted_average_voltage": avg_v,
        "voltage_profile": profile,
        "warnings": warnings,
        "created_at": record.created_at.isoformat(),
    }

@router.get("/history")
def get_history(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (
        db.query(PSPrediction)
        .filter(PSPrediction.user_id == user.id)
        .order_by(PSPrediction.created_at.desc())
        .limit(50)
        .all()
    )
    return [
        {
            "id": r.id,
            "input_method": r.input_method,
            "working_ion": r.working_ion,
            "charged_formula": r.charged_formula,
            "discharged_formula": r.discharged_formula,
            "space_group": r.space_group,
            "crystal_system": r.crystal_system,
            "cif_filename": r.cif_filename,
            "predicted_average_voltage": r.predicted_voltage,
            "voltage_profile": json.loads(r.profile_json),
            "warnings": json.loads(r.warnings_json),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]