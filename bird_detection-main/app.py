import uuid
import logging
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
import numpy as np
import cv2
from werkzeug.exceptions import HTTPException

# Initialize Flask app
app = Flask(__name__)

# Configure Secret Key for session management and flash messages
app.secret_key = 'b71b3f1d62db6acf7ce31041bf86b74e'  # Replace with a secure random key in production

# Configure upload settings
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / 'static' / 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Ensure upload and logs folders exist
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
LOG_FOLDER = BASE_DIR / 'logs'
LOG_FOLDER.mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    filename=LOG_FOLDER / 'app.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger()

# Load the trained model
try:
    model_path = BASE_DIR / 'best_gib_classifier.keras'
    if not model_path.exists():
        logger.error(f"Model file not found at {model_path}")
        raise FileNotFoundError(f"Model file not found at {model_path}")
    model = load_model(str(model_path))
    logger.info("Model loaded successfully.")
except Exception as e:
    logger.exception("Failed to load the model.")
    model = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def validate_image(file_path):
    """Validate if the file is a valid image using OpenCV"""
    img = cv2.imread(str(file_path))
    if img is None:
        return False
    return True

def generate_unique_filename(filename):
    ext = filename.rsplit('.', 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    return unique_name

def predict_image(file_path):
    logger.info(f"Starting prediction for file: {file_path}")
    try:
        # Load and prepare image for prediction using OpenCV
        img = cv2.imread(str(file_path))
        if img is None:
            raise ValueError(f"Failed to load image from {file_path}")
        
        img = cv2.resize(img, (224, 224))  # Resize to match model input size
        img = img.astype("float32") / 255.0  # Normalize the image
        img_array = np.expand_dims(img, axis=0)  # Add batch dimension

        # Prediction
        prediction = model.predict(img_array)
        probability = prediction[0][0]

        if probability <= 0.5:
            logger.info("Great Indian Bustard detected")
            return "Great Indian Bustard Detected!"
        else:
            logger.info("No Bustard detected")
            return "No Bustard Detected!!"
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        logger.exception("Error during prediction")
        return f"An error occurred during prediction: {e}"

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash("No file part in the request")
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash("No selected file")
            return redirect(request.url)

        if file and allowed_file(file.filename):
            try:
                # Secure filename and save the file
                filename = secure_filename(file.filename)
                unique_filename = generate_unique_filename(filename)
                file_path = UPLOAD_FOLDER / unique_filename
                file.save(file_path)

                # Validate if the uploaded file is a valid image
                if not validate_image(file_path):
                    flash("Invalid image file.")
                    logger.error(f"Invalid image file: {file_path}")
                    return redirect(request.url)

                # Make a prediction
                result = predict_image(file_path)
                flash(result)  # Display result in the UI
                logger.info(f"Prediction result: {result}")
                return render_template('index.html', result=result, image_file=unique_filename)

            except Exception as e:
                flash(f"An error occurred: {e}")
                logger.error(f"An error occurred during file processing: {e}")
                return redirect(request.url)

        else:
            flash("File format not allowed. Please upload an image (PNG, JPG, JPEG, GIF).")
            return redirect(request.url)
    
    return render_template('index.html', result=None, image_file=None)

@app.errorhandler(HTTPException)
def handle_exception(e):
    # Log the exception and provide a generic message to the user
    logger.error(f"HTTP Exception: {e}")
    flash(f"An error occurred: {e.description}")
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)

    