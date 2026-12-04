import os
import cv2
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory
from safety_detection import process_frame, draw_results, SCRIPT_DIR

# Import DIP modules
from dip.image_enhancement import enhance_image
from dip.vest_segmentation import segment_vest_colors, match_segmentation_with_yolo, draw_segmentation_overlay
from dip.edge_analysis import detect_edges_canny, detect_edges_sobel, detect_edges_laplacian, inspect_all_detections
from dip.metrics import compute_image_quality_report
from dip.visualization import create_dip_comparison_grid

app = Flask(__name__, template_folder="templates", static_folder="static")

SAMPLES_DIR = os.path.join(SCRIPT_DIR, "Q1", "test", "images")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/samples")
def get_samples():
    """List sample test images available in Q1/test/images"""
    if not os.path.exists(SAMPLES_DIR):
        return jsonify([])
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')
    samples = [f for f in os.listdir(SAMPLES_DIR) if os.path.splitext(f)[1].lower() in valid_exts]
    return jsonify(sorted(samples)[:25])

@app.route("/api/sample/<path:filename>")
def serve_sample(filename):
    """Serve a sample test image"""
    return send_from_directory(SAMPLES_DIR, filename)

@app.route("/api/detect", methods=["POST"])
def detect():
    """
    Unified Inference & DIP Processing Endpoint:
    Accepts multipart file or JSON with base64 image along with optional DIP parameters.
    """
    conf = 0.4
    dip_params = {}
    img_bgr = None

    if "file" in request.files:
        file = request.files["file"]
        conf = float(request.form.get("conf", 0.4))
        # Parse DIP params from form if present
        dip_params = {
            "enhance": request.form.get("dip_enhance", "none"),
            "gamma": float(request.form.get("dip_gamma", 0.6)),
            "clahe_clip": float(request.form.get("dip_clahe_clip", 2.5)),
            "segment": request.form.get("dip_segment", "false").lower() == "true",
            "vest_color": request.form.get("dip_vest_color", "all"),
            "edges": request.form.get("dip_edges", "none"),
            "canny_low": int(request.form.get("dip_canny_low", 50)),
            "canny_high": int(request.form.get("dip_canny_high", 150)),
            "compare_grid": request.form.get("dip_compare_grid", "false").lower() == "true"
        }
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    elif request.is_json:
        data = request.get_json()
        conf = float(data.get("conf", 0.4))
        sample_name = data.get("sample")
        base64_data = data.get("image")
        dip_params = data.get("dip", {})
        
        if sample_name:
            sample_path = os.path.join(SAMPLES_DIR, os.path.basename(sample_name))
            if os.path.exists(sample_path):
                img_bgr = cv2.imread(sample_path)
        elif base64_data:
            if "," in base64_data:
                base64_data = base64_data.split(",", 1)[1]
            raw_bytes = base64.b64decode(base64_data)
            np_arr = np.frombuffer(raw_bytes, np.uint8)
            img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        return jsonify({"success": False, "error": "No valid image provided"}), 400

    dip_timings = {}
    enhanced_frame = img_bgr

    # DIP Feature A: Image Enhancement
    enhance_method = dip_params.get("enhance", "none")
    if enhance_method and enhance_method != "none":
        gamma_val = float(dip_params.get("gamma", 0.6))
        clahe_clip = float(dip_params.get("clahe_clip", 2.5))
        enhanced_frame, enh_t = enhance_image(
            img_bgr,
            method=enhance_method,
            gamma=gamma_val,
            clip_limit=clahe_clip
        )
        dip_timings["enhancement_ms"] = round(enh_t, 2)

    # Core YOLOv8 Inference on frame (enhanced or original)
    detection_input = enhanced_frame if (enhance_method and enhance_method != "none") else img_bgr
    persons_data, counts, _ = process_frame(detection_input, conf=conf)
    annotated = draw_results(detection_input, persons_data, counts)

    # DIP Feature B: Classical Color Segmentation
    seg_info = None
    seg_mask = None
    if dip_params.get("segment"):
        color_preset = dip_params.get("vest_color", "all")
        seg_res = segment_vest_colors(detection_input, color_preset=color_preset)
        seg_mask = seg_res["morph_mask"]
        match_res = match_segmentation_with_yolo(seg_res["candidates"], persons_data)
        annotated = draw_segmentation_overlay(annotated, seg_res, match_res)
        
        seg_info = {
            "candidates_count": len(seg_res["candidates"]),
            "matched_count": match_res["matched_count"],
            "total_yolo_vests": match_res["total_yolo_vests"],
            "match_rate": match_res["match_rate"]
        }
        dip_timings["segmentation_ms"] = seg_res["time_ms"]

    # DIP Feature C: Edge Detection & Contour Inspection
    edge_map = None
    edge_info = None
    edge_method = dip_params.get("edges", "none")
    if edge_method and edge_method != "none":
        if edge_method == "canny":
            low_t = int(dip_params.get("canny_low", 50))
            high_t = int(dip_params.get("canny_high", 150))
            edge_map = detect_edges_canny(detection_input, low_threshold=low_t, high_threshold=high_t)
        elif edge_method == "sobel":
            edge_map = detect_edges_sobel(detection_input)["magnitude"]
        elif edge_method == "laplacian":
            edge_map = detect_edges_laplacian(detection_input)

        edge_insp = inspect_all_detections(detection_input, persons_data)
        edge_info = {
            "method": edge_method,
            "regions_inspected": edge_insp["total_regions_inspected"],
            "inspections": [
                {
                    "label": r["label"],
                    "edge_density_pct": r["edge_density_pct"],
                    "primary_circularity": r["primary_circularity"],
                    "primary_solidity": r["primary_solidity"]
                }
                for r in edge_insp["inspections"]
            ]
        }
        dip_timings["edge_analysis_ms"] = edge_insp["time_ms"]

    # DIP Quality Metrics
    dip_metrics = {
        "original": compute_image_quality_report(img_bgr)
    }
    if enhance_method and enhance_method != "none":
        dip_metrics["enhanced"] = compute_image_quality_report(enhanced_frame)

    # Optional 4-Panel Comparison Grid
    comparison_img_data = None
    if dip_params.get("compare_grid"):
        grid = create_dip_comparison_grid(
            original=img_bgr,
            enhanced=enhanced_frame if (enhance_method and enhance_method != "none") else None,
            segmented=seg_mask,
            edges=edge_map
        )
        _, grid_buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        comparison_img_data = f"data:image/jpeg;base64,{base64.b64encode(grid_buf).decode('utf-8')}"

    # Encode annotated image
    _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    encoded_img = base64.b64encode(buffer).decode("utf-8")

    total = counts["total"]
    compliance_rate = round((counts["safe"] / total * 100), 1) if total > 0 else 100.0

    serializable_persons = []
    for p in persons_data:
        serializable_persons.append({
            "box": [int(v) for v in p["box"]],
            "status": p["status"],
            "has_helmet": bool(p["has_helmet"]),
            "helmet_conf": round(float(p["helmet_conf"]), 2),
            "has_vest": bool(p["has_vest"]),
            "vest_conf": round(float(p["vest_conf"]), 2),
        })

    return jsonify({
        "success": True,
        "annotated_image": f"data:image/jpeg;base64,{encoded_img}",
        "comparison_grid_image": comparison_img_data,
        "counts": counts,
        "compliance_rate": compliance_rate,
        "persons": serializable_persons,
        "dip_metrics": dip_metrics,
        "dip_segmentation": seg_info,
        "dip_edges": edge_info,
        "dip_timings": dip_timings
    })

if __name__ == "__main__":
    print("="*60)
    print("🚀 Safety Vest & Helmet Detection Web App with Classical DIP Modules")
    print("👉 Open in your browser: http://127.0.0.1:5001")
    print("="*60)
    app.run(host="127.0.0.1", port=5001, debug=False)
