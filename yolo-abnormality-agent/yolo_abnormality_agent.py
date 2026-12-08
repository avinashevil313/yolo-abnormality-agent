import json
import os
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from google import genai
from google.genai import errors, types

client = genai.Client()

# Load YOLO model once at startup.
# Replace 'yolo11n.pt' with your custom-trained abnormality weights (e.g., 'best_xray_yolo.pt')
MODEL_WEIGHTS = os.environ.get("YOLO_WEIGHTS_PATH", "yolo11n.pt")
yolo_model = YOLO(MODEL_WEIGHTS)

# =====================================================================
# 1. YOLO OBJECT & ABNORMALITY DETECTION TOOLS
# =====================================================================

def run_yolo_detection(
    image_path: str,
    output_path: str = "yolo_detected.png",
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    apply_clahe: bool = False,
) -> str:
    """Runs YOLO object/abnormality detection and saves an annotated bounding-box image."""
    img = cv2.imread(image_path)
    if img is None:
        return json.dumps({"error": f"Could not read image at {image_path}"})

    proc_img = img.copy()
    if apply_clahe:
        lab = cv2.cvtColor(proc_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        proc_img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # Run YOLO inference
    results = yolo_model.predict(
        source=proc_img,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False,
    )[0]

    h, w = img.shape[:2]
    detections = []

    # Draw bounding boxes cleanly
    annotated = proc_img.copy()
    for idx, box in enumerate(results.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = round(float(box.conf[0]), 3)
        cls_id = int(box.cls[0])
        label = results.names[cls_id]

        box_w, box_h = x2 - x1, y2 - y1
        area_pct = round(((box_w * box_h) / (w * h)) * 100, 2)

        detections.append({
            "detection_id": idx + 1,
            "class_name": label,
            "confidence": conf,
            "bbox_xyxy": [x1, y1, x2, y2],
            "relative_area_percent": area_pct,
        })

        # Color-code by confidence (Red = high confidence anomaly, Amber = moderate)
        color = (0, 0, 255) if conf >= 0.5 else (0, 165, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        tag = f"#{idx+1} {label} ({conf:.2f})"
        cv2.putText(
            annotated,
            tag,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    cv2.imwrite(output_path, annotated)

    return json.dumps({
        "status": "success",
        "model_used": MODEL_WEIGHTS,
        "image_size": f"{w}x{h}",
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "clahe_applied": apply_clahe,
        "total_detections": len(detections),
        "detections": detections,
    })


def crop_detected_abnormality(
    image_path: str,
    bbox_xyxy: list[int],
    crop_output_path: str = "zoomed_roi.png",
    padding_px: int = 25,
) -> str:
    """Crops and contrast-enhances a detected bounding box for detailed visual verification."""
    img = cv2.imread(image_path)
    if img is None:
        return json.dumps({"error": "Image not found"})

    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1 = max(0, x1 - padding_px)
    y1 = max(0, y1 - padding_px)
    x2 = min(w, x2 + padding_px)
    y2 = min(h, y2 + padding_px)

    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return json.dumps({"error": "Invalid bounding box coordinates"})

    # Upscale small crops 2x so subtle textures/abnormalities are clearer
    crop_upscaled = cv2.resize(crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(crop_output_path, crop_upscaled)

    return json.dumps({
        "status": "success",
        "cropped_image_saved_to": crop_output_path,
        "crop_dimensions": f"{crop_upscaled.shape[1]}x{crop_upscaled.shape[0]}",
    })


# =====================================================================
# 2. AGENT SYSTEM PROMPT & AUTONOMOUS EXECUTION LOOP
# =====================================================================

SYSTEM_INSTRUCTION = """
You are an expert Computer Vision & YOLO Abnormality Detection AI Agent.
Follow this exact autonomous workflow for every image:
1. Call `run_yolo_detection` first with `conf_threshold=0.25` and `apply_clahe=False`.
2. If `total_detections == 0` (no objects/abnormalities found), automatically retry `run_yolo_detection` with `conf_threshold=0.12` and `apply_clahe=True` to catch subtle, low-contrast features.
3. If detections are found, pick the highest-confidence or most critical detection and call `crop_detected_abnormality` using its `bbox_xyxy` coordinates so an isolated high-res crop is generated.
4. Provide a clear, structured engineering & inspection report covering:
   - Model & threshold parameters used
   - Summary table of all detected objects/abnormalities (ID, Class, Confidence, Bounding Box, Relative Area %)
   - Risk/confidence interpretation and a clear disclaimer that automated detections require human expert verification.
"""

def run_yolo_agent(image_path: str, user_goal: str, detected_out: str = "yolo_detected.png", crop_out: str = "zoomed_roi.png") -> str:
    tools = [run_yolo_detection, crop_detected_abnormality]
    func_map = {fn.__name__: fn for fn in tools}
    raw_pil = Image.open(image_path)

    scoped_prompt = (
        f"{SYSTEM_INSTRUCTION}\n"
        f"CRITICAL PATHS: Save annotated detection image to '{detected_out}' "
        f"and zoomed crop image to '{crop_out}'."
    )

    candidate_models = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]

    for model_name in candidate_models:
        try:
            chat = client.chats.create(
                model=model_name,
                config=types.GenerateContentConfig(
                    system_instruction=scoped_prompt,
                    tools=tools,
                ),
            )

            response = chat.send_message([
                raw_pil,
                f"Image path on disk: '{image_path}'. Task: {user_goal}",
            ])

            while response.function_calls:
                tool_responses = []
                for call in response.function_calls:
                    result_str = func_map[call.name](**call.args)
                    tool_responses.append(
                        types.Part.from_function_response(
                            name=call.name,
                            response={"result": result_str},
                        )
                    )
                response = chat.send_message(tool_responses)

            return response.text

        except errors.ServerError as e:
            if e.code == 503:
                continue
            raise
    return "All models temporarily busy. Please try again."


if __name__ == "__main__":
    if os.path.exists("sample_xray.png"):
        print(run_yolo_agent("sample_xray.png", "Detect objects or abnormalities and isolate the primary region of interest."))
    else:
        print("Place an image in the folder or launch yolo_app.py for the web interface.")