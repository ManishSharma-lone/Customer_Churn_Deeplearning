# RetainIQ — Customer Churn Prediction (FastAPI + Vanilla JS)

Full-stack web application connecting your existing trained **Keras 3 Sequential Neural Network** (`customer.pkl`) with a **FastAPI** backend and a responsive **HTML5 / CSS3 / Vanilla JavaScript** frontend.

---

## Project Structure

```text
Customer Churn/
├── backend/
│   ├── main.py             # FastAPI app, Pydantic validation, preprocessing & endpoints
│   ├── build_scaler.py     # Reconstructs & verifies StandardScaler from Churn_Modelling.csv
│   ├── customer.pkl        # Copy of the existing trained Keras Sequential model
│   ├── scaler.pkl          # Exact reconstructed StandardScaler (fitted on x_train)
│   └── requirements.txt    # Backend Python dependencies
├── frontend/
│   ├── index.html          # Semantic HTML5 layout
│   ├── style.css           # Modern SaaS CSS3 design (no frameworks)
│   └── script.js           # Dynamic form builder, validation, Fetch API integration
├── Churn_Modelling.csv     # Original dataset (preserved untouched)
├── Customer _Churn.ipynb   # Original training notebook (preserved untouched)
├── customer.pkl            # Original saved model (preserved untouched)
└── README.md               # Setup, run, and testing instructions
```

---

## Model & Preprocessing Summary

Inspected directly from `Customer _Churn.ipynb` and `customer.pkl`:

- **Model**: Keras 3.15.1 `Sequential` ANN — `Dense(11, relu)` → `Dense(11, relu)` → `Dense(1, sigmoid)` (276 trainable parameters)
- **Verified Test Accuracy** (of the saved `customer.pkl` on `test_size=0.2, random_state=1`, `n=2000`): **85.50%**
- **Dropped Columns**: `RowNumber`, `CustomerId`, `Surname`
- **One-Hot Encoding**: `pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)`
  - `France` → `Geography_Germany=0, Geography_Spain=0`
  - `Germany` → `Geography_Germany=1, Geography_Spain=0`
  - `Spain` → `Geography_Germany=0, Geography_Spain=1`
  - `Female` → `Gender_Male=0`
  - `Male` → `Gender_Male=1`
- **Exact Feature Order (11 features)**:
  `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, `Geography_Germany`, `Geography_Spain`, `Gender_Male`
- **Scaling**: `StandardScaler` fitted on `x_train` (`scaler.pkl`, rebuilt via `backend/build_scaler.py` because the original notebook pickled only the model)
- **Classification Rule**: `sigmoid_probability >= 0.5` → `1` (`Churn`), else `0` (`Retain`)

> **Note on Keras Backend**: `backend/main.py` first attempts standard `pickle.load()` using Keras. If a heavy backend (TensorFlow / PyTorch / JAX) is not installed, it automatically executes the **exact `float32` layer weights and activations** embedded inside `customer.pkl` via `h5py` + NumPy — with zero modifications to the saved model.

---

## Quick Start (Local Setup)

### 1. Activate the virtual environment (or create one)

```powershell
# Using the existing .venv created in this project:
.\.venv\Scripts\Activate.ps1

# Or create a fresh one:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

*(Optional)* Rebuild and verify `scaler.pkl` at any time:

```powershell
python backend\build_scaler.py
```

### 2. Start the FastAPI Backend

```powershell
uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

- Health check: `http://127.0.0.1:8000/`
- Dynamic form schema: `http://127.0.0.1:8000/features`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 3. Start the Frontend

In a second terminal:

```powershell
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open **`http://127.0.0.1:5500`** in your browser.  
*(You can change the FastAPI backend URL directly from the **API URL** button in the top navigation bar.)*

---

## API Testing Instructions

### Health Check (`GET /`)

```powershell
Invoke-RestMethod http://127.0.0.1:8000/
```

### Valid Prediction (`POST /predict`)

```powershell
$body = @{
  CreditScore     = 502
  Geography       = "France"
  Gender          = "Female"
  Age             = 42
  Tenure          = 8
  Balance         = 159660.8
  NumOfProducts   = 3
  HasCrCard       = 1
  IsActiveMember  = 0
  EstimatedSalary = 113931.57
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

Example response:

```json
{
  "prediction": 1,
  "label": "Churn",
  "churn_probability": 0.9499,
  "retention_probability": 0.0501,
  "confidence": 0.9499,
  "risk_level": "High",
  "threshold": 0.5,
  "model_architecture": "Keras Sequential ANN (11 -> 11 -> 11 -> 1, Sigmoid)"
}
```

### Using `curl` (macOS / Linux / Git Bash)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"CreditScore":550,"Geography":"France","Gender":"Male","Age":47,"Tenure":2,"Balance":0,"NumOfProducts":2,"HasCrCard":1,"IsActiveMember":1,"EstimatedSalary":97057.28}'
```

### Interactive Docs

Visit `http://127.0.0.1:8000/docs` to test valid, missing, and invalid payloads visually using Swagger UI.
