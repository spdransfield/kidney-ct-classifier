# Kidney CT Pathology Classifier

Computer vision model for classifying kidney conditions from CT scans.

## Overview

Multi-class classifier built with Azure Custom Vision to identify kidney pathologies from CT imaging. Trained on 2,000 images (500 per class) and tested on 400 holdout images.

**Classes:** Normal, Cyst, Tumor, Stone

**Test Accuracy:** 93.25%
- Normal: 100%
- Cyst: 92%
- Tumor: 82%
- Stone: 99%

## Tech Stack

- **Model:** Azure Custom Vision
- **Backend:** Python, Flask
- **Dataset:** Kaggle CT Kidney Dataset

## Setup

1. Install dependencies:
```bash
pip install flask azure-cognitiveservices-vision-customvision pillow python-dotenv
```

2. Configure Azure credentials in `config/.env`:
```
PREDICTION_KEY=your_key
PREDICTION_ENDPOINT=your_endpoint
PROJECT_ID=your_project_id
PUBLISHED_NAME=your_iteration_name
```

3. Run web interface:
```bash
cd app
python app.py
```

4. Open `http://localhost:5000`

## Project Structure
```
CTKidneyPathClassifier/
├── app/
│   ├── app.py              # Flask web server
│   └── templates/
│       └── index.html      # UI
├── scripts/
│   ├── classifier.py       # Core classification logic
│   └── test_accuracy.py    # Testing script
└── config/
    └── .env               # Azure credentials
```

## Testing

Run accuracy test on unseen images:
```bash
cd scripts
python test_accuracy.py
```

## Usage

Upload a kidney CT scan image through the web interface to get classification results with confidence scores for each pathology type.