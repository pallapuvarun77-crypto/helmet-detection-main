from pathlib import Path
import uuid

from django.conf import settings
from django.shortcuts import render
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from django.views.decorators.http import require_POST
from PIL import Image, UnidentifiedImageError

MODEL_PATH = Path(settings.BASE_DIR) / "models" / "best.pt"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# Lazy-load once per Django process, not on every request.
_model = None

def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}. "
                "Copy your trained best.pt into the models folder."
            )
        from ultralytics import YOLO
        _model = YOLO(str(MODEL_PATH))
    return _model

def home(request):
    return render(request, "detector/index.html")

@require_POST
def detect(request):
    uploaded = request.FILES.get("image")
    if not uploaded:
        return render(request, "detector/index.html",
                      {"error": "Please choose an image first."})

    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return render(request, "detector/index.html",
                      {"error": "Upload JPG, JPEG, PNG, BMP or WEBP image."})

    if uploaded.size > MAX_UPLOAD_BYTES:
        return render(request, "detector/index.html",
                      {"error": "Image must be 10 MB or smaller."})

    try:
        # Validate that the uploaded file is a real image.
        image = Image.open(uploaded)
        image.verify()
        uploaded.seek(0)
    except (UnidentifiedImageError, OSError):
        return render(request, "detector/index.html",
                      {"error": "The uploaded file is not a valid image."})

    upload_name = f"uploads/{uuid.uuid4().hex}{suffix}"
    saved_input = default_storage.save(upload_name, ContentFile(uploaded.read()))
    input_path = Path(settings.MEDIA_ROOT) / saved_input

    try:
        model = get_model()
        predictions = model.predict(
            source=str(input_path),
            conf=0.25,
            imgsz=640,
            verbose=False,
        )
        result = predictions[0]

        # Ultralytics returns an annotated BGR image.
        plotted = result.plot()
        from PIL import Image as PILImage
        import numpy as np

        output_name = f"results/{uuid.uuid4().hex}.jpg"
        output_path = Path(settings.MEDIA_ROOT) / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        PILImage.fromarray(plotted[:, :, ::-1]).save(output_path, quality=92)

        detections = []
        names = result.names
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                detections.append({
                    "name": names.get(class_id, str(class_id)),
                    "confidence": round(confidence * 100, 2),
                })

        return render(request, "detector/result.html", {
            "input_url": settings.MEDIA_URL + saved_input.replace("\\\\", "/"),
            "result_url": settings.MEDIA_URL + output_name,
            "detections": detections,
            "count": len(detections),
        })

    except FileNotFoundError as exc:
        return render(request, "detector/index.html", {"error": str(exc)})
    except Exception as exc:
        return render(request, "detector/index.html",
                      {"error": f"Detection failed: {exc}"})
