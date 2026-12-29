"""FastAPI Backend for Bank Customer Churn Prediction.

Serves the existing trained Keras Sequential neural network saved in
`customer.pkl` alongside the exact reconstructed `StandardScaler` (`scaler.pkl`)
matching `Customer _Churn.ipynb`.

Exact training preprocessing reproduced here:
1. Dropped columns: RowNumber, CustomerId, Surname
2. One-hot encoding: pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)
   - France  -> Geography_Germany=0, Geography_Spain=0
   - Germany -> Geography_Germany=1, Geography_Spain=0
   - Spain   -> Geography_Germany=0, Geography_Spain=1
   - Female  -> Gender_Male=0
   - Male    -> Gender_Male=1
3. Exact feature order (11 features):
   CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard,
   IsActiveMember, EstimatedSalary, Geography_Germany, Geography_Spain, Gender_Male
4. Feature scaling: StandardScaler fitted on x_train (test_size=0.2, random_state=1)
5. Model output: Sigmoid probability >= 0.5 -> Churn (1), else Retain (0)
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import io
import json
import logging
import os
import pickle
import tempfile
import zipfile

# Default to tensorflow if installed; Keras 3.16's numpy backend has an
# upstream import bug requiring jax, so load_artifacts() also supports
# executing the exact pickled Sequential weights via h5py + NumPy.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Logging & Paths
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("churn_api")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "customer.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

DECISION_THRESHOLD = 0.5

# Exact column order expected by both StandardScaler and customer.pkl
FEATURE_COLUMNS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Geography_Germany",
    "Geography_Spain",
    "Gender_Male",
]

# Dynamic frontend form schema kept in sync with CustomerInput below
FORM_GROUPS = [
    {
        "id": "profile",
        "title": "Customer Profile",
        "fields": [
            {
                "name": "Geography",
                "label": "Geography",
                "type": "radio",
                "required": True,
                "fullWidth": True,
                "hint": "Country",
                "options": [
                    {"value": "France", "label": "France"},
                    {"value": "Germany", "label": "Germany"},
                    {"value": "Spain", "label": "Spain"},
                ],
            },
            {
                "name": "Gender",
                "label": "Gender",
                "type": "radio",
                "required": True,
                "hint": "Category",
                "options": [
                    {"value": "Female", "label": "Female"},
                    {"value": "Male", "label": "Male"},
                ],
            },
            {
                "name": "Age",
                "label": "Age",
                "type": "number",
                "required": True,
                "min": 18,
                "max": 100,
                "step": 1,
                "integer": True,
                "placeholder": "18 – 100",
                "hint": "Years",
            },
            {
                "name": "CreditScore",
                "label": "Credit Score",
                "type": "number",
                "required": True,
                "min": 300,
                "max": 850,
                "step": 1,
                "integer": True,
                "placeholder": "300 – 850",
                "hint": "300–850",
                "fullWidth": True,
            },
        ],
    },
    {
        "id": "account",
        "title": "Account & Financial Details",
        "fields": [
            {
                "name": "Tenure",
                "label": "Tenure",
                "type": "number",
                "required": True,
                "min": 0,
                "max": 10,
                "step": 1,
                "integer": True,
                "placeholder": "0 – 10",
                "hint": "Years (0–10)",
            },
            {
                "name": "NumOfProducts",
                "label": "Number of Products",
                "type": "select",
                "required": True,
                "integer": True,
                "min": 1,
                "max": 4,
                "hint": "1–4",
                "options": [
                    {"value": "1", "label": "1 Product"},
                    {"value": "2", "label": "2 Products"},
                    {"value": "3", "label": "3 Products"},
                    {"value": "4", "label": "4 Products"},
                ],
            },
            {
                "name": "Balance",
                "label": "Account Balance",
                "type": "number",
                "required": True,
                "min": 0,
                "max": 10000000,
                "step": 0.01,
                "integer": False,
                "placeholder": "e.g. 0 or 85000.50",
                "hint": "≥ 0",
            },
            {
                "name": "EstimatedSalary",
                "label": "Estimated Salary",
                "type": "number",
                "required": True,
                "min": 0,
                "max": 10000000,
                "step": 0.01,
                "integer": False,
                "placeholder": "e.g. 75000.00",
                "hint": "≥ 0",
            },
        ],
    },
    {
        "id": "engagement",
        "title": "Membership & Engagement",
        "fields": [
            {
                "name": "HasCrCard",
                "label": "Has Credit Card",
                "type": "radio",
                "required": True,
                "integer": True,
                "hint": "0 or 1",
                "options": [
                    {"value": "1", "label": "Yes"},
                    {"value": "0", "label": "No"},
                ],
            },
            {
                "name": "IsActiveMember",
                "label": "Active Member",
                "type": "radio",
                "required": True,
                "integer": True,
                "hint": "0 or 1",
                "options": [
                    {"value": "1", "label": "Yes"},
                    {"value": "0", "label": "No"},
                ],
            },
        ],
    },
]

# ---------------------------------------------------------------------------
# Application State (loaded ONCE on startup)
# ---------------------------------------------------------------------------
artifacts = {
    "model": None,
    "scaler": None,
    "model_loader": None,
    "model_error": None,
    "scaler_error": None,
}


class PickledKerasNumpyRunner:
    """Executes the exact layers/weights stored inside a pickled Keras 3 .pkl file.

    Used automatically when no heavy Keras backend (TensorFlow / PyTorch / JAX)
    is installed in the runtime environment. Reads the original `config.json`
    and `model.weights.h5` embedded inside `customer.pkl` without modifying the
    saved model, architecture, or float32 weights.
    """

    def __init__(self, model_path: Path):
        raw = model_path.read_bytes()
        zip_start = raw.find(b"PK\x03\x04")
        zip_end = raw.rfind(b"PK\x05\x06")
        if zip_start == -1 or zip_end == -1:
            raise ValueError("customer.pkl does not contain an embedded Keras archive.")

        import h5py  # Imported lazily so it's only needed for the fallback path

        zip_bytes = raw[zip_start : zip_end + 22]
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            config = json.loads(zf.read("config.json").decode("utf-8"))
            h5_bytes = zf.read("model.weights.h5")

        self.layers = []
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
            tmp.write(h5_bytes)
            tmp_path = tmp.name

        try:
            with h5py.File(tmp_path, "r") as h5:
                layer_group = h5["layers"]
                for layer_cfg in config["config"]["layers"]:
                    if layer_cfg["class_name"] == "InputLayer":
                        continue
                    if layer_cfg["class_name"] != "Dense":
                        raise ValueError(
                            f"Unsupported layer type: {layer_cfg['class_name']}"
                        )
                    name = layer_cfg["config"]["name"]
                    activation = layer_cfg["config"]["activation"]
                    if activation not in ("relu", "sigmoid", "linear"):
                        raise ValueError(f"Unsupported activation: {activation}")
                    kernel = np.array(layer_group[name]["vars"]["0"], dtype=np.float32)
                    bias = np.array(layer_group[name]["vars"]["1"], dtype=np.float32)
                    self.layers.append((name, activation, kernel, bias))
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if not self.layers:
            raise ValueError("No Dense layers were extracted from customer.pkl.")

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:  # noqa: ARG002
        out = np.asarray(x, dtype=np.float32)
        for _, activation, kernel, bias in self.layers:
            out = out @ kernel + bias
            if activation == "relu":
                out = np.maximum(0.0, out)
            elif activation == "sigmoid":
                out = 1.0 / (1.0 + np.exp(-np.clip(out, -88.0, 88.0)))
        return out


def load_artifacts() -> None:
    """Load the saved ML model and StandardScaler once at startup."""
    if MODEL_PATH.exists():
        # Primary path: native pickle.load() using Keras + backend (TF/Torch/JAX)
        try:
            with open(MODEL_PATH, "rb") as f:
                artifacts["model"] = pickle.load(f)
            artifacts["model_loader"] = f"pickle (keras:{os.environ.get('KERAS_BACKEND', 'default')})"
            artifacts["model_error"] = None
            logger.info(
                "Loaded ML model from %s via %s", MODEL_PATH, artifacts["model_loader"]
            )
        except (ModuleNotFoundError, ImportError) as exc:
            logger.warning(
                "Native Keras backend unavailable (%s); loading exact embedded weights "
                "from %s via h5py + NumPy.",
                exc,
                MODEL_PATH.name,
            )
            try:
                artifacts["model"] = PickledKerasNumpyRunner(MODEL_PATH)
                artifacts["model_loader"] = "embedded-h5py-numpy (exact float32 weights)"
                artifacts["model_error"] = None
                logger.info(
                    "Loaded ML model from %s via %s",
                    MODEL_PATH,
                    artifacts["model_loader"],
                )
            except Exception as fallback_exc:
                artifacts["model"] = None
                artifacts["model_loader"] = None
                artifacts["model_error"] = str(fallback_exc)
                logger.exception("Fallback model load failed for %s", MODEL_PATH)
        except Exception as exc:
            artifacts["model"] = None
            artifacts["model_loader"] = None
            artifacts["model_error"] = str(exc)
            logger.exception("Failed to load model from %s", MODEL_PATH)
    else:
        artifacts["model_error"] = f"Model file not found: {MODEL_PATH.name}"
        logger.error(artifacts["model_error"])

    if SCALER_PATH.exists():
        try:
            artifacts["scaler"] = joblib.load(SCALER_PATH)
            artifacts["scaler_error"] = None
            logger.info("Loaded StandardScaler from %s", SCALER_PATH)
        except Exception as exc:
            artifacts["scaler"] = None
            artifacts["scaler_error"] = str(exc)
            logger.exception("Failed to load scaler from %s", SCALER_PATH)
    else:
        artifacts["scaler_error"] = (
            f"Scaler file not found: {SCALER_PATH.name}. "
            "Run `python build_scaler.py` to generate it from Churn_Modelling.csv."
        )
        logger.error(artifacts["scaler_error"])


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield
    artifacts["model"] = None
    artifacts["scaler"] = None


# ---------------------------------------------------------------------------
# FastAPI App & CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "FastAPI service wrapping the existing Keras Sequential neural network "
        "(customer.pkl) for bank customer churn prediction."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow communication from local HTML/JS frontends (Live Server, Python http.server, file://)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Exception Handlers
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    """Return concise, human-readable validation errors for invalid/missing inputs."""
    readable_errors = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", []) if part != "body"]
        field_name = ".".join(loc) if loc else "request"
        readable_errors.append(f"{field_name}: {err.get('msg', 'Invalid value')}")

    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation failed. Please check your input values.",
            "details": readable_errors,
        },
    )


# ---------------------------------------------------------------------------
# Pydantic Request & Response Models
# ---------------------------------------------------------------------------
class CustomerInput(BaseModel):
    """Validated raw customer input mirroring Churn_Modelling.csv features."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    CreditScore: int = Field(
        ...,
        ge=300,
        le=850,
        description="Customer credit score (300 to 850).",
    )
    Geography: Literal["France", "Germany", "Spain"] = Field(
        ...,
        description="Customer country (one-hot encoded with France as reference).",
    )
    Gender: Literal["Female", "Male"] = Field(
        ...,
        description="Customer gender (one-hot encoded with Female as reference).",
    )
    Age: int = Field(
        ...,
        ge=18,
        le=100,
        description="Customer age in years (18 to 100).",
    )
    Tenure: int = Field(
        ...,
        ge=0,
        le=10,
        description="Number of years the customer has been with the bank (0 to 10).",
    )
    Balance: float = Field(
        ...,
        ge=0.0,
        le=10_000_000.0,
        allow_inf_nan=False,
        description="Customer bank account balance (>= 0).",
    )
    NumOfProducts: int = Field(
        ...,
        ge=1,
        le=4,
        description="Number of bank products used by the customer (1 to 4).",
    )
    HasCrCard: Literal[0, 1] = Field(
        ...,
        description="Whether the customer holds a credit card (1 = Yes, 0 = No).",
    )
    IsActiveMember: Literal[0, 1] = Field(
        ...,
        description="Whether the customer is an active member (1 = Yes, 0 = No).",
    )
    EstimatedSalary: float = Field(
        ...,
        ge=0.0,
        le=10_000_000.0,
        allow_inf_nan=False,
        description="Estimated annual salary (>= 0).",
    )


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    churn_probability: float
    retention_probability: float
    confidence: float
    risk_level: str
    threshold: float
    model_architecture: str


# ---------------------------------------------------------------------------
# Preprocessing Helper
# ---------------------------------------------------------------------------
def preprocess_input(data: CustomerInput) -> np.ndarray:
    """Convert raw validated JSON input into the exact scaled (1, 11) array."""
    row = {
        "CreditScore": data.CreditScore,
        "Age": data.Age,
        "Tenure": data.Tenure,
        "Balance": float(data.Balance),
        "NumOfProducts": data.NumOfProducts,
        "HasCrCard": int(data.HasCrCard),
        "IsActiveMember": int(data.IsActiveMember),
        "EstimatedSalary": float(data.EstimatedSalary),
        # Exact drop_first=True encoding matching pandas alphabetical sorting:
        # Geography: ['France', 'Germany', 'Spain'] -> drops 'France'
        "Geography_Germany": data.Geography == "Germany",
        "Geography_Spain": data.Geography == "Spain",
        # Gender: ['Female', 'Male'] -> drops 'Female'
        "Gender_Male": data.Gender == "Male",
    }

    input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    scaled = artifacts["scaler"].transform(input_df)
    return np.asarray(scaled, dtype=np.float32)


def classify_risk(churn_prob: float) -> str:
    if churn_prob >= 0.7:
        return "High"
    if churn_prob >= 0.4:
        return "Moderate"
    return "Low"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
def health_check():
    """Verify that the FastAPI server, model, and scaler are ready."""
    model_loaded = artifacts["model"] is not None
    scaler_loaded = artifacts["scaler"] is not None
    return {
        "status": "running" if (model_loaded and scaler_loaded) else "degraded",
        "message": (
            "Customer Churn Prediction API is running and ready."
            if (model_loaded and scaler_loaded)
            else "API is running, but required ML artifacts failed to load."
        ),
        "model_loaded": model_loaded,
        "scaler_loaded": scaler_loaded,
        "model_file": MODEL_PATH.name,
        "scaler_file": SCALER_PATH.name,
        "model_loader": artifacts["model_loader"],
        "keras_backend": os.environ.get("KERAS_BACKEND", "default"),
        "feature_count": len(FEATURE_COLUMNS),
        "model_features": FEATURE_COLUMNS,
        "decision_threshold": DECISION_THRESHOLD,
        "errors": {
            k: v
            for k, v in {
                "model": artifacts["model_error"],
                "scaler": artifacts["scaler_error"],
            }.items()
            if v is not None
        },
    }


@app.get("/features", tags=["Schema"])
def get_features():
    """Return dynamic form metadata matching CustomerInput and training feature order."""
    return {
        "groups": FORM_GROUPS,
        "model_features": FEATURE_COLUMNS,
        "decision_threshold": DECISION_THRESHOLD,
        "categorical_reference": {
            "Geography": "France (Geography_Germany=0, Geography_Spain=0)",
            "Gender": "Female (Gender_Male=0)",
        },
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_churn(customer: CustomerInput):
    """Run churn prediction using the loaded Keras neural network and StandardScaler."""
    if artifacts["model"] is None or artifacts["scaler"] is None:
        missing = []
        if artifacts["model"] is None:
            missing.append(artifacts["model_error"] or "Model not loaded")
        if artifacts["scaler"] is None:
            missing.append(artifacts["scaler_error"] or "Scaler not loaded")
        raise HTTPException(
            status_code=503,
            detail=f"Service unavailable — artifacts not ready: {'; '.join(missing)}",
        )

    try:
        features_scaled = preprocess_input(customer)
        raw_output = artifacts["model"].predict(features_scaled, verbose=0)
        churn_prob = float(np.clip(np.asarray(raw_output).ravel()[0], 0.0, 1.0))

        if not np.isfinite(churn_prob):
            raise ValueError("Model returned a non-finite probability value.")

        prediction = 1 if churn_prob >= DECISION_THRESHOLD else 0
        retention_prob = 1.0 - churn_prob
        confidence = churn_prob if prediction == 1 else retention_prob

        return PredictionResponse(
            prediction=prediction,
            label="Churn" if prediction == 1 else "Retain",
            churn_probability=round(churn_prob, 4),
            retention_probability=round(retention_prob, 4),
            confidence=round(confidence, 4),
            risk_level=classify_risk(churn_prob),
            threshold=DECISION_THRESHOLD,
            model_architecture="Keras Sequential ANN (11 -> 11 -> 11 -> 1, Sigmoid)",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed for input: %s", customer.model_dump())
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {exc}",
        ) from exc
