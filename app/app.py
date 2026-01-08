## Kidney CT Classifier Webapp ##
## Flask app for testing ##

from flask import Flask, render_template, request, jsonify
import os
import sys

### import classifier ##
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.classifier import KidneyClassifier


app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

## create upload folder ##
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

### init ###
classifier = KidneyClassifier()


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})

    file = request.files['file']

    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})

    if file and allowed_file(file.filename):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        result = classifier.classify_image(filepath)
        return jsonify(result)

    return jsonify({'success': False, 'error': 'Invalid file type'})


if __name__ == '__main__':
    print("=" * 60)
    print("Kidney CT Classifier - Web Interface")
    print("=" * 60)
    print("Server running at: http://localhost:5000")
    print("Press CTRL+C to quit")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)