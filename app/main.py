from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
from torchvision import transforms
import io
import os
import gdown
from dotenv import load_dotenv

# Import your model classes
from app.models.brain_tumor_model import BrainTumorModel
from app.models.stroke_model import StrokeModel
from app.models.parkinson_model import ParkinsonModel
from app.models.hemorrhagic_model import HemorrhagicModel

load_dotenv()

app = FastAPI()

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Model Loading ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_class, model_path_env_var):
    MODEL_PATH = os.getenv(model_path_env_var)
    MODEL_URL = os.getenv(f"{model_path_env_var.replace('_PATH', '_URL')}")
    
    print(f"Loading model: {model_path_env_var}")
    print(f"Model path: {MODEL_PATH}")
    print(f"Model URL: {MODEL_URL}")
    
    if not MODEL_PATH or not MODEL_URL:
        raise ValueError(f"Missing environment variables for {model_path_env_var}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading {model_path_env_var} model...")
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        
        try:
            # Extract file ID from Google Drive URL
            if "drive.google.com" in MODEL_URL:
                if "/d/" in MODEL_URL:
                    file_id = MODEL_URL.split("/d/")[1].split("/")[0]
                    print(f"Extracted file ID: {file_id}")
                    # Use gdown with file ID directly
                    gdown.download(f"https://drive.google.com/uc?id={file_id}", MODEL_PATH, quiet=False)
                else:
                    print("Could not extract file ID from URL")
                    return None
            else:
                gdown.download(MODEL_URL, MODEL_PATH, quiet=False)
                
        except Exception as e:
            print(f"Download failed: {e}")
            return None
    
    # Check if the downloaded file is valid
    if os.path.exists(MODEL_PATH):
        file_size = os.path.getsize(MODEL_PATH)
        print(f"Model file size: {file_size} bytes")
        
        # Check if file is too small (likely an error page)
        if file_size < 1000:  # Less than 1KB is suspicious for a model file
            print("File too small, checking content...")
            with open(MODEL_PATH, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline()
                print(f"First line of file: {first_line[:100]}...")
                if first_line.startswith('<!DOCTYPE') or first_line.startswith('<html'):
                    print("ERROR: Downloaded file is HTML, not a model file!")
                    os.remove(MODEL_PATH)  # Remove the bad file
                    return None
    
    try:
        model = model_class()
        print(f"Loading model weights from {MODEL_PATH}")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
        model.to(device)
        model.eval()
        print(f"Successfully loaded {model_path_env_var}")
        return model
    except Exception as e:
        print(f"Error loading model {model_path_env_var}: {e}")
        # If loading fails, remove the corrupted file
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        return None

# Try to load models with error handling
models = {}
model_configs = [
    ("brain-tumor", BrainTumorModel, "BRAIN_TUMOR_MODEL_PATH"),
    ("stroke", StrokeModel, "STROKE_MODEL_PATH"),
    ("parkinson", ParkinsonModel, "PARKINSON_MODEL_PATH"),
    ("hemorrhagic", HemorrhagicModel, "HEMORRHAGIC_MODEL_PATH"),
]

for model_name, model_class, env_var in model_configs:
    try:
        model = load_model(model_class, env_var)
        if model is not None:
            models[model_name] = model
            print(f"✓ {model_name} model loaded successfully")
        else:
            print(f"✗ {model_name} model failed to load")
    except Exception as e:
        print(f"✗ {model_name} model error: {e}")

print(f"\nLoaded {len(models)} out of {len(model_configs)} models")
print(f"Available models: {list(models.keys())}")

class_names = {
    "brain-tumor": ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary'],
    "stroke": ['Bleeding', 'Ischemia', 'Normal'],
    "parkinson": ["Normal", "Parkinson's"],
    "hemorrhagic": ["Hemorrhagic", "Normal"],
}

# Image Transformations
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

@app.get("/")
def root():
    return {
        "message": "NeuroScopeAI Diagnostics API is running",
        "loaded_models": list(models.keys()),
        "total_models": len(models)
    }

@app.post("/predict/{model_type}")
async def predict(model_type: str, file: UploadFile = File(...)):
    if model_type not in models:
        return JSONResponse(
            status_code=404, 
            content={
                "message": f"Model '{model_type}' not found or failed to load",
                "available_models": list(models.keys())
            }
        )

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        model = models[model_type]
        outputs = model(image)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
        prediction = class_names[model_type][predicted_idx.item()]
        
    return JSONResponse(content={
        "prediction": prediction,
        "confidence": round(confidence.item() * 100, 2)
    })