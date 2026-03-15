import os
import io
import base64
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for Flask
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from flask import Flask, request, render_template, jsonify
from torchvision import transforms, models
from datetime import datetime
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import gdown


app = Flask(__name__)
MODEL_PATH = 'model/resnet50_intel.pt'

if not os.path.exists(MODEL_PATH):
    os.makedirs('model', exist_ok=True)
    print("Downloading model...")
    gdown.download(
        'https://drive.google.com/file/d/1pqvREwC8hL0ROgB6rrSzj6UipVCIWHJW/view?usp=sharing',
        MODEL_PATH,
        quiet=False
    )
# ── Config ──────────────────────────────────────────
UPLOAD_FOLDER = 'static/uploads'
MODEL_PATH    = 'model/resnet50_intel.pt'
HISTORY_CSV   = 'data/prediction_history.csv'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Load Model ───────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

checkpoint   = torch.load(MODEL_PATH, map_location=device)
class_to_idx = checkpoint['class_to_idx']
idx_to_class = {int(k): v for k, v in checkpoint['idx_to_class'].items()}

model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.fc.in_features, 6)
)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

print(f"Model loaded on {device}")

# ── Transform ────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ── Helper: Grad-CAM ─────────────────────────────────
def generate_gradcam(image_pil, predicted_idx):
    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    tensor = transform(image_pil).unsqueeze(0).to(device)
    targets = [ClassifierOutputTarget(predicted_idx)]
    grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]

    # Convert PIL to numpy for overlay
    img_resized = image_pil.resize((150, 150))
    img_np = np.array(img_resized).astype(np.float32) / 255.0
    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    # Side by side: original + heatmap
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img_resized)
    axes[0].set_title('Original', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(visualization)
    axes[1].set_title('Grad-CAM Heatmap', fontsize=12)
    axes[1].axis('off')

    plt.suptitle(f'Model focused on: {idx_to_class[predicted_idx]}', fontsize=13)
    plt.tight_layout()

    # Convert to base64 string to embed in HTML
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return img_base64

# ── Helper: Save to history CSV ──────────────────────
def save_to_history(filename, predicted_class, confidence):
    record = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'filename': filename,
        'predicted_class': predicted_class,
        'confidence': round(confidence, 4)
    }
    if os.path.exists(HISTORY_CSV):
        df = pd.read_csv(HISTORY_CSV)
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    else:
        df = pd.DataFrame([record])
    df.to_csv(HISTORY_CSV, index=False)

# ── Routes ───────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    image = Image.open(filepath).convert('RGB')
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs   = torch.softmax(outputs, dim=1)[0]
        top_idx = probs.argmax().item()

    predicted_class = idx_to_class[top_idx]
    confidence      = probs[top_idx].item()
    all_probs       = {idx_to_class[i]: round(probs[i].item(), 4) for i in range(len(idx_to_class))}

    # Generate Grad-CAM
    gradcam_b64 = generate_gradcam(image, top_idx)

    save_to_history(file.filename, predicted_class, confidence)

    return jsonify({
        'predicted_class': predicted_class,
        'confidence': round(confidence * 100, 2),
        'all_probabilities': all_probs,
        'gradcam_image': gradcam_b64
    })

@app.route('/history')
def history():
    if os.path.exists(HISTORY_CSV):
        df = pd.read_csv(HISTORY_CSV)
        records = df.to_dict(orient='records')
        # Class distribution for chart
        class_counts = df['predicted_class'].value_counts().to_dict()
    else:
        records = []
        class_counts = {}
    return render_template('history.html', records=records, class_counts=json.dumps(class_counts))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)