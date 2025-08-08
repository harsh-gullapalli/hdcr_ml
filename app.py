from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import base64
import io

app = Flask(__name__)

# Load pre-trained model once at startup for efficiency
model = load_model('models/best_val_loss_model.h5')
class_names = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert PIL image to model-ready numpy array."""
    image = image.convert('L').resize((28, 28))
    array = 255 - np.array(image)  # invert colors: white background, dark text
    array = array / 255.0
    return array.reshape(1, 28, 28, 1)

@app.route('/')
def index():
    """Render the drawing board."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle drawing data and return model predictions."""
    data_url = request.json.get('image')
    content = data_url.split(',')[1]
    image = Image.open(io.BytesIO(base64.b64decode(content)))
    processed = preprocess_image(image)
    preds = model.predict(processed)[0]
    top = preds.argsort()[-3:][::-1]
    results = [
        {"label": class_names[i], "confidence": float(preds[i])}
        for i in top
    ]
    return jsonify(results=results)

if __name__ == '__main__':
    app.run(debug=True)
