# NeuroScopeAI — Neurological MRI & CT Classification API

Multi-task PyTorch ResNet18 + FastAPI inference platform for neurological MRI and CT classification across four clinical domains: brain tumors (MRI), stroke (CT), Parkinson's disease, and cerebral hemorrhage (CT). Companion frontend: [`nathnael-desta/brain-tumor-front`](https://github.com/nathnael-desta/brain-tumor-front).

![NeuroScopeAI Live Inference Results](docs/assets/inference-results.png)

---

## Problem & Approach

Radiological triage of neurological emergencies and neurodegenerative conditions requires distinguishing subtle structural and vascular patterns across heterogeneous MRI and CT scans—often under tight turnaround constraints. **NeuroScopeAI** exposes four dedicated image-classification models behind a unified FastAPI inference service so a single web interface can route uploaded scans to condition-specific classifiers.

Instead of relying solely on a standard off-the-shelf backbone, each classifier (`StrokeModel`, `HemorrhagicModel`, `ParkinsonModel`, and `BrainTumorModel`) uses a **dual-branch hybrid architecture**:

1. **Transfer-Learning Branch (`ResNet18`)**: A pretrained `torchvision.models.resnet18(weights=True)` backbone with the input stem (`conv1`, `bn1`) frozen, `layer1`–`layer4` fine-tuned (`requires_grad=True`), and `fc` replaced by `nn.Identity()` to emit a **512-dimensional** semantic embedding.
2. **Parallel Local-Feature CNN Branch**: A custom 4-stage convolutional network (`3 → 32 → 64 → 128 → 256` channels, `3×3` kernels, ReLU activations, `2×2` max pooling, and `Dropout(0.5)`) extracting spatial features from the `224×224` input into a **50,176-dimensional** flattened vector (`256 × 14 × 14`).
3. **Feature Fusion Head**: Concatenates both branches into a **50,688-dimensional** representation fed into `Linear(50688, 512) → ReLU → Linear(512, num_classes)`, returning softmax class probabilities and top-1 confidence.

---

## System Architecture

```mermaid
flowchart LR
    Client["Next.js Client<br/>(brain-tumor-front)"] -->|POST /predict/{model_type}<br/>multipart image| API["FastAPI App<br/>(app/main.py)"]

    subgraph Startup["Startup Weight Loader (load_model)"]
        Env[".env Paths & URLs"] --> Check{"Local .pth<br/>exists & valid?"}
        Check -- No --> GDrive["gdown Google Drive<br/>Auto-Download"]
        GDrive --> Check
        Check -- Yes --> Weights["Load state_dict<br/>(CPU / CUDA)"]
    end

    API --> Prep["Image Preprocessing<br/>RGB -> Resize(256) -> CenterCrop(224)<br/>-> ToTensor -> ImageNet Normalize"]

    Prep --> M1["BrainTumorModel<br/>ResNet18 + 4-CNN -> 4 classes"]
    Prep --> M2["StrokeModel<br/>ResNet18 + 4-CNN -> 3 classes"]
    Prep --> M3["HemorrhagicModel<br/>ResNet18 + 4-CNN -> 2 classes"]
    Prep --> M4["ParkinsonModel<br/>ResNet18 + 4-CNN -> 2 classes"]

    Weights -.-> M1 & M2 & M3 & M4

    M1 & M2 & M3 & M4 --> Resp["JSON Response<br/>{prediction, confidence %}"]
    Resp --> Client

    Client -.->|"UI Feedback Hook<br/>(Planned Persistence)"| AuthDB[("PostgreSQL / Supabase<br/>Auth & Feedback Loop (Planned)")]
```

---

## Key Features & Model Architectures

### 1. Dual-Branch PyTorch Classifiers (`app/models/*.py`)

![Dual-Branch ResNet18 and Custom CNN Fusion Architecture](docs/assets/model-architecture.png)

All four condition classifiers share the same dual-branch ResNet18 + custom CNN design:

- **ResNet18 Freezing & Fine-Tuning**:
  - Loads `torchvision.models.resnet18(weights=True)`.
  - Initially sets `param.requires_grad = False` for all parameters, keeping the initial `conv1` + `bn1` stem frozen.
  - Explicitly sets `param.requires_grad = True` for `layer1`, `layer2`, `layer3`, `layer4`, and `fc` (with `self.resnet.fc = nn.Identity()` prior to concatenation).
- **Custom CNN Branch**:
  - Four convolutional stages: `Conv2d(3, 32, 3, padding=1)` → `Conv2d(32, 64, 3, padding=1)` → `Conv2d(64, 128, 3, padding=1)` → `Conv2d(128, 256, 3, padding=1)` (`BatchNorm2d` layers `bn1`–`bn4` are also initialized on the module), each followed by `F.relu` and `MaxPool2d(2, 2)`, plus `Dropout(0.5)` and `torch.flatten(x, 1)`.
- **Fusion Classifier**:
  - `torch.cat((resnet_features, x), dim=1)` (`512 + 50,176 = 50,688` features) → `fc1 = Linear(50688, 512)` → `F.relu` → `fc2 = Linear(512, num_classes)`.

| Model Key | Model Class | Source File | Output Classes | Class Labels |
| :--- | :--- | :--- | :---: | :--- |
| `brain-tumor` | `BrainTumorModel` | [`app/models/brain_tumor_model.py`](app/models/brain_tumor_model.py) | 4 | `Glioma`, `Meningioma`, `No Tumor`, `Pituitary` |
| `stroke` | `StrokeModel` | [`app/models/stroke_model.py`](app/models/stroke_model.py) | 3 | `Bleeding`, `Ischemia`, `Normal` |
| `parkinson` | `ParkinsonModel` | [`app/models/parkinson_model.py`](app/models/parkinson_model.py) | 2 | `Normal`, `Parkinson's` |
| `hemorrhagic` | `HemorrhagicModel` | [`app/models/hemorrhagic_model.py`](app/models/hemorrhagic_model.py) | 2 | `Hemorrhagic`, `Normal` |

### 2. Input Preprocessing & Inference Pipeline (`app/main.py`)

Uploaded images are decoded via `PIL.Image.open(...).convert("RGB")` and transformed identically across all models:

```python
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
```

Inference runs inside `torch.no_grad()` on `cuda` (if available) or `cpu`, applying `torch.nn.functional.softmax(outputs, dim=1)` and returning:

```json
{
  "prediction": "Glioma",
  "confidence": 94.12
}
```

### 3. Resilient Google Drive Model Loader (`load_model`)

- Reads per-model `<PREFIX>_MODEL_PATH` and `<PREFIX>_MODEL_URL` environment variables.
- Automatically extracts Google Drive file IDs (`/d/<file_id>`) and downloads missing `.pth` checkpoints via `gdown`.
- Guards against Google Drive HTML quota/error pages by inspecting `< 1000`-byte files for `<!DOCTYPE` / `<html` headers and cleaning up corrupted downloads instead of crashing the entire FastAPI process.

### 4. API Endpoints & Feedback / Auth Status

Implemented in [`app/main.py`](app/main.py):

- `GET /` — Health check returning `message`, `loaded_models`, and `total_models`.
- `POST /predict/{model_type}` — Accepts `multipart/form-data` (`file`) for `brain-tumor`, `stroke`, `parkinson`, or `hemorrhagic`. Returns `404` with `available_models` if a model is missing or failed to load.

> **Note on Auth & Feedback Loop:** The companion frontend ([`brain-tumor-front`](https://github.com/nathnael-desta/brain-tumor-front)) includes UI controls for clinical prediction feedback (`Correct` / `Incorrect` and `Send for Training`). Backend persistence (PostgreSQL/Supabase `users` and `feedback` tables, JWT authentication, and `/feedback` / `/admin/*` endpoints) is planned for future backend integration and is not yet wired into `app/main.py`.

---

## Evaluation Metrics & Datasets

Evaluated via [`scripts/evaluate.py`](scripts/evaluate.py) (`torch` on CUDA) against the held-out test splits (`3,816` images total):

| Model | Test Split (`n`) | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `BrainTumorModel` (4-class) | Brain MRI (`1,311`) | **99.24%** | 99.20% | 99.17% | **99.18%** | **0.9998** |
| `StrokeModel` (3-class) | Brain Stroke CT (`653`) | **90.66%** | 90.88% | 90.76% | **90.71%** | **0.9815** |
| `ParkinsonModel` (2-class) | Parkinson's (`493`) | **96.96%** | 97.00% | 96.93% | **96.95%** | **0.9960** |
| `HemorrhagicModel` (2-class) | Intracranial Hemorrhage (`1,359`) | **99.85%** | 99.85% | 99.85% | **99.85%** | **0.9999** |

![NeuroScopeAI Benchmark Comparison](docs/assets/model-performance.png)

![NeuroScopeAI Confusion Matrices](docs/assets/confusion-matrices.png)

---

## Tech Stack

- **API Framework:** FastAPI, Uvicorn
- **Deep Learning & Vision:** PyTorch (`torch`), Torchvision (`torchvision` ResNet18), Pillow
- **Model Distribution & Config:** `gdown`, `python-dotenv`
- **Deployment Target:** Render Python 3.10 Web Service ([`render.yaml`](render.yaml))

---

## Quickstart & Reproducibility

### 1. Clone the Repository

```bash
git clone https://github.com/nathnael-desta/brain-tumor.git
cd brain-tumor
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables

[`.env.example`](.env.example) provides the template for each model's local checkpoint path and optional Google Drive fallback URL:

```env
BRAIN_TUMOR_MODEL_PATH=model_weights/brain_tumor.pth
BRAIN_TUMOR_MODEL_URL=https://drive.google.com/file/d/<FILE_ID>/view?usp=drive_link

STROKE_MODEL_PATH=model_weights/stroke.pth
STROKE_MODEL_URL=https://drive.google.com/file/d/<FILE_ID>/view?usp=drive_link

PARKINSON_MODEL_PATH=model_weights/parkinson.pth
PARKINSON_MODEL_URL=https://drive.google.com/file/d/<FILE_ID>/view?usp=drive_link

HEMORRHAGIC_MODEL_PATH=model_weights/hemorrhagic.pth
HEMORRHAGIC_MODEL_URL=https://drive.google.com/file/d/<FILE_ID>/view?usp=drive_link
```

### 4. Run the API Server

Local development:

```bash
uvicorn app.main:app --reload
```

Production command (configured in [`render.yaml`](render.yaml)):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 10000
```

Once running, the API is available at `http://localhost:8000` (interactive OpenAPI docs at `http://localhost:8000/docs`).

---

## Project Structure

```text
brain-tumor/
├── app/
│   ├── main.py                        # FastAPI app, preprocessing, gdown loader, / & /predict/{model_type}
│   └── models/
│       ├── __init__.py
│       ├── brain_tumor_model.py       # Dual-branch ResNet18 + CNN (4 classes)
│       ├── hemorrhagic_model.py       # Dual-branch ResNet18 + CNN (2 classes)
│       ├── parkinson_model.py         # Dual-branch ResNet18 + CNN (2 classes)
│       └── stroke_model.py            # Dual-branch ResNet18 + CNN (3 classes)
├── docs/
│   └── assets/
│       ├── confusion-matrices.png     # Held-out test confusion matrices (n=3,816)
│       ├── inference-results.png      # Live MRI inference UI screenshot
│       ├── model-architecture.png     # Dual-branch CNN/ResNet18 diagram
│       ├── model-performance.png      # Accuracy / Macro-F1 / ROC-AUC chart
│       └── neuroscope-dashboard.png   # Frontend companion UI screenshot
├── scripts/
│   └── evaluate.py                    # Held-out test evaluation & plot generator
├── .env.example                       # Model path & Drive URL template
├── .gitignore
├── LICENSE                            # MIT License
├── README.md
├── render.yaml                        # Render Python 3.10 deployment config
└── requirements.txt                   # FastAPI, PyTorch, Torchvision, Pillow, gdown, python-dotenv
```

---

## Medical Disclaimer

This software is intended strictly for **educational and research purposes**. It is not a certified medical device and must not be used for clinical diagnosis or treatment decisions without qualified medical supervision.

---

## License

Licensed under the [MIT License](LICENSE).
