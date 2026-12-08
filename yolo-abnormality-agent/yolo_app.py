import os
import tempfile
import gradio as gr
from PIL import Image
from yolo_abnormality_agent import run_yolo_agent

def analyze_with_yolo_agent(uploaded_image_path: str, task_prompt: str):
    if not uploaded_image_path:
        return None, None, "Please upload an image first."

    with tempfile.TemporaryDirectory() as work_dir:
        detected_path = os.path.join(work_dir, "detected.png")
        crop_path = os.path.join(work_dir, "zoomed_crop.png")

        report = run_yolo_agent(
            image_path=uploaded_image_path,
            user_goal=task_prompt,
            detected_out=detected_path,
            crop_out=crop_path,
        )

        raw_pil = Image.open(uploaded_image_path)
        det_img = Image.open(detected_path).copy() if os.path.exists(detected_path) else raw_pil
        crop_img = Image.open(crop_path).copy() if os.path.exists(crop_path) else raw_pil

        return det_img, crop_img, report

with gr.Blocks(title="YOLO Object & Abnormality Detection Agent") as demo:
    gr.Markdown("# 🎯 YOLO Object & Abnormality Detection AI Agent")
    gr.Markdown("Upload any scan or inspection photo. The agent runs YOLO detection, automatically retries with CLAHE enhancement if contrast is low, crops the highest-priority region for inspection, and generates a structured report.")

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="filepath", label="1. Upload Image (X-Ray / Defect / Photo)")
            goal_input = gr.Textbox(
                value="Detect all objects or abnormalities, tune thresholds if contrast is low, and zoom into the primary detection.",
                label="2. Detection Goal",
                lines=2,
            )
            submit_btn = gr.Button("Run YOLO Agent", variant="primary")

        with gr.Column(scale=1):
            det_output = gr.Image(label="YOLO Bounding Box Detections")
            crop_output = gr.Image(label="2x Zoomed Region of Interest (ROI)")

    report_output = gr.Markdown(label="Agent Detection Report")

    submit_btn.click(
        fn=analyze_with_yolo_agent,
        inputs=[img_input, goal_input],
        outputs=[det_output, crop_output, report_output],
    )

if __name__ == "__main__":
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
    )