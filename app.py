from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import os
import base64
import re
from model import AnimeCNN
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

app = Flask(__name__)
CORS(app)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "models/best_balanced.pth"
DATASET_PATH = "dataset"
IMG_SIZE = 128
AI_THRESHOLD = 0.40

classes = ['AI', 'Human']
model = None

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

def load_model():
    global model
    model = AnimeCNN(num_classes=2)

    if os.path.exists(MODEL_PATH):
        try:
            checkpoint = torch.load(
                MODEL_PATH,
                map_location=DEVICE,
                weights_only=False
            )

            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                metadata = checkpoint.get('metadata', {})
                print("[MODEL] Loaded with metadata")
                print(f"F1: {metadata.get('best_f1', 'N/A')}")
            else:
                model.load_state_dict(checkpoint)
                print("[MODEL] Loaded (legacy)")

        except Exception as e:
            print(f"[ERROR] Load model: {e}")
    else:
        print("[WARNING] Model not found")

    model.to(DEVICE)
    model.eval()

def decode_base64_image(image_data):
    if ',' in image_data:
        image_data = image_data.split(',')[1]
    image_bytes = base64.b64decode(image_data)
    return Image.open(io.BytesIO(image_bytes)).convert('RGB')

def get_next_filename(category):
    folder = os.path.join(DATASET_PATH, category)
    os.makedirs(folder, exist_ok=True)

    prefix = 'A' if category == 'AI' else 'H'
    existing = [f for f in os.listdir(folder) if f.startswith(prefix)]

    numbers = []
    for f in existing:
        match = re.search(rf'{prefix}(\d+)\.png', f)
        if match:
            numbers.append(int(match.group(1)))

    next_num = max(numbers) + 1 if numbers else 1
    return f"{prefix}{next_num}.png"

def save_image(image_data, category):
    image = decode_base64_image(image_data)
    filename = get_next_filename(category)

    folder = os.path.join(DATASET_PATH, category)
    filepath = os.path.join(folder, filename)

    image.save(filepath, "PNG")

    return filename, filepath

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        if not data or 'image' not in data:
            return jsonify({'success': False, 'error': 'No image provided'}), 400

        image = decode_base64_image(data['image'])
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)[0]

        prob_ai = probs[0].item()
        prob_human = probs[1].item()

        if prob_ai >= AI_THRESHOLD:
            prediction = 'AI'
            confidence = prob_ai
            class_idx = 0
        else:
            prediction = 'Human'
            confidence = prob_human
            class_idx = 1

        ai_percent = round(prob_ai * 100, 2)
        human_percent = round(prob_human * 100, 2)

        return jsonify({
            'success': True,
            'prediction': prediction,
            'confidence': round(confidence * 100, 2),
            'class_idx': class_idx,

            'raw': {
                'ai': ai_percent,
                'human': human_percent
            },

            'raw_prob_ai': ai_percent,
            'raw_prob_human': human_percent
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/save', methods=['POST'])
def save():
    try:
        data = request.get_json()
        category = data.get('category')
        image_data = data.get('image')

        if category not in ['AI', 'Human']:
            return jsonify({'success': False, 'error': 'Invalid category'}), 400

        filename, path = save_image(image_data, category)

        return jsonify({
            'success': True,
            'message': f'Saved to {category}',
            'filename': filename
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/correct', methods=['POST'])
def correct():
    try:
        data = request.get_json()
        category = data.get('correct_category')
        image_data = data.get('image')

        if category not in ['AI', 'Human']:
            return jsonify({'success': False, 'error': 'Invalid category'}), 400

        filename, path = save_image(image_data, category)

        return jsonify({
            'success': True,
            'message': 'Correction saved',
            'filename': filename
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def stats():
    try:
        def count(folder):
            path = os.path.join(DATASET_PATH, folder)
            if not os.path.exists(path):
                return 0
            return len([
                f for f in os.listdir(path)
                if f.endswith(('.png', '.jpg', '.jpeg'))
            ])

        ai = count('AI')
        human = count('Human')

        return jsonify({
            'success': True,
            'ai': ai,
            'human': human,
            'total': ai + human
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    os.makedirs(DATASET_PATH, exist_ok=True)
    os.makedirs(os.path.join(DATASET_PATH, 'AI'), exist_ok=True)
    os.makedirs(os.path.join(DATASET_PATH, 'Human'), exist_ok=True)
    os.makedirs('models', exist_ok=True)

    load_model()

    app.run(debug=True, host='0.0.0.0', port=5000)