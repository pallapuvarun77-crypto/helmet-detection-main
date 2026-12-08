# Helmet Detection — Django + YOLO

This project connects a web frontend (HTML/CSS) to a Django backend that runs your trained YOLO helmet-detection model.

## Important: add your trained model

Your uploaded notebook contains the dataset preparation, YOLOv8 training and evaluation code. It does **not** include the trained weights file.

1. Run the training cells in Google Colab.
2. Download `best.pt` from `/content/runs/helmet_detection/weights/best.pt`.
3. Place the real file at `models/best.pt` in this project.

Expected:
```
models/
    best.pt
```

## Run on Windows

Open Command Prompt or PowerShell in this project folder.

### 1. Create a virtual environment
```bat
py -m venv venv
```

### 2. Activate it
PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```
Command Prompt:
```bat
venv\Scripts\activate
```

### 3. Install packages
```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Note: PyTorch/Ultralytics installation can take some time. For CPU inference, the default PyTorch installation is sufficient. For GPU inference, install the PyTorch build compatible with your CUDA setup from the official PyTorch installation selector.

### 4. Run database setup
```bat
python manage.py migrate
```

### 5. Start Django
```bat
python manage.py runserver
```

### 6. Open the website
Visit:
http://127.0.0.1:8000/

Upload a JPG/PNG image and click **Detect helmets**. The backend calls YOLO and returns an annotated image plus class/confidence details.

## How frontend and backend connect

- `templates/detector/index.html`: upload form and frontend.
- `static/css/style.css`: page styling.
- `detector/views.py`: receives the image, loads YOLO, runs prediction and prepares results.
- `models/best.pt`: your trained model weights.
- `media/uploads/`: original uploaded images.
- `media/results/`: annotated prediction images.

## Notes

- The class labels shown by the site come from the trained model's own class mapping. The exact labels depend on the dataset annotations in your notebook.
- The prediction confidence threshold is set to `0.25` in `detector/views.py`.
- This is a local development setup (`DEBUG=True`), not a production deployment configuration.
- Do not upload untrusted model files or expose this development server publicly.
