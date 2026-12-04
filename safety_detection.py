import cv2
import numpy as np
from ultralytics import YOLO
import os
import sys
import time
import argparse
import glob

# Optional Digital Image Processing (DIP) imports
try:
    from dip.image_enhancement import enhance_image, compare_enhancements
    from dip.vest_segmentation import segment_vest_colors, match_segmentation_with_yolo, draw_segmentation_overlay
    from dip.edge_analysis import detect_edges_canny, detect_edges_sobel, detect_edges_laplacian, inspect_all_detections
    from dip.metrics import compute_image_quality_report
    from dip.visualization import create_dip_comparison_grid
    DIP_MODULES_AVAILABLE = True
except ImportError:
    DIP_MODULES_AVAILABLE = False

# Load models
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(SCRIPT_DIR, "Q1", "runs", "detect", "vest_helmet_final", "weights", "best.pt")
VEST_MODEL_PATH = os.environ.get("VEST_MODEL_PATH", DEFAULT_MODEL_PATH)

if not os.path.exists(VEST_MODEL_PATH):
    alt_path = os.path.join("Q1", "runs", "detect", "vest_helmet_final", "weights", "best.pt")
    if os.path.exists(alt_path):
        VEST_MODEL_PATH = alt_path
    else:
        print(f"Error: Model weights not found at {os.path.abspath(VEST_MODEL_PATH)}")
        exit(1)

vest_model = YOLO(VEST_MODEL_PATH)
person_model_path = os.path.join(SCRIPT_DIR, 'yolov8n.pt')
person_model = YOLO(person_model_path if os.path.exists(person_model_path) else 'yolov8n.pt')

# Configuration
DEFAULT_CONFIDENCE = 0.4
DISPLAY_FONT = cv2.FONT_HERSHEY_SIMPLEX
MAX_DISPLAY_WIDTH = 960

# Colors (BGR) matching project README specification:
# Green = Safe (Helmet + Vest)
# Yellow = Vest only
# Cyan = Helmet only
# Red = Unsafe (No gear)
COLOR_SAFE = (0, 255, 0)          # Green: Helmet + Vest
COLOR_VEST_ONLY = (0, 255, 255)   # Yellow: Vest only
COLOR_HELMET_ONLY = (255, 255, 0) # Cyan: Helmet only
COLOR_UNSAFE = (0, 0, 255)        # Red: No gear
COLOR_INFO = (255, 255, 255)      # White
COLOR_BG = (20, 20, 20)           # Dark overlay
COLOR_HELMET_BOX = (255, 215, 0)  # Bright Cyan/Gold for helmet box
COLOR_VEST_BOX = (50, 205, 50)    # Lime Green for vest box

class FPSCounter:
    def __init__(self):
        self.prev_time = 0
        self.fps = 0.0
    
    def update(self):
        curr_time = time.time()
        if self.prev_time > 0:
            delta = curr_time - self.prev_time
            if delta > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / delta) if self.fps > 0 else 1.0 / delta
        self.prev_time = curr_time
        return self.fps

def process_frame(frame, fps_counter=None, conf=DEFAULT_CONFIDENCE):
    """
    Process each frame:
    1. Detect persons using yolov8n
    2. Crop person regions and detect safety equipment (helmets & vests) using best.pt
    3. Classify individuals into SAFE, PARTIAL (Helmet or Vest), or UNSAFE
    """
    if fps_counter is not None:
        fps_counter.update()
    
    # 1. Detect persons
    person_results = person_model(frame, classes=[0], conf=conf, verbose=False)
    person_boxes = person_results[0].boxes.xyxy.cpu().numpy().astype(int)
    
    persons_data = []
    counts = {
        'total': len(person_boxes),
        'safe': 0,
        'vest_only': 0,
        'helmet_only': 0,
        'unsafe': 0
    }
    
    frame_h, frame_w = frame.shape[:2]
    
    for box in person_boxes:
        x1, y1, x2, y2 = box
        person_w = x2 - x1
        person_h = y2 - y1
        
        # Proportional padding for better equipment context
        pad_x = max(5, int(person_w * 0.05))
        pad_y = max(5, int(person_h * 0.05))
        
        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(frame_w, x2 + pad_x)
        crop_y2 = min(frame_h, y2 + pad_y)
        
        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0 or min(crop.shape[:2]) < 20:
            continue
        
        # 2. Safety equipment detection in person crop
        equip_results = vest_model(crop, conf=conf, verbose=False)
        
        max_vest_conf = 0.0
        max_helmet_conf = 0.0
        vest_box = None
        helmet_box = None
        
        person_area = person_w * person_h
        
        for e_box in equip_results[0].boxes:
            cls_id = int(e_box.cls)
            e_conf = float(e_box.conf.item())
            ex1, ey1, ex2, ey2 = map(int, e_box.xyxy[0])
            e_area = (ex2 - ex1) * (ey2 - ey1)
            
            # Map crop coordinates back to full frame coordinates
            abs_box = (crop_x1 + ex1, crop_y1 + ey1, crop_x1 + ex2, crop_y1 + ey2)
            
            # Class 1: person_with_helmet
            if cls_id == 1 and e_conf > max_helmet_conf:
                max_helmet_conf = e_conf
                helmet_box = abs_box
            
            # Class 2: person_with_vest
            elif cls_id == 2 and e_conf > max_vest_conf:
                # Discard tiny spurious detections
                if e_area > 0.03 * person_area:
                    max_vest_conf = e_conf
                    vest_box = abs_box
        
        has_helmet = max_helmet_conf > 0
        has_vest = max_vest_conf > 0
        
        # 3. Classify compliance status
        if has_helmet and has_vest:
            status = "SAFE"
            color = COLOR_SAFE
            counts['safe'] += 1
        elif has_vest and not has_helmet:
            status = "VEST ONLY"
            color = COLOR_VEST_ONLY
            counts['vest_only'] += 1
        elif has_helmet and not has_vest:
            status = "HELMET ONLY"
            color = COLOR_HELMET_ONLY
            counts['helmet_only'] += 1
        else:
            status = "UNSAFE"
            color = COLOR_UNSAFE
            counts['unsafe'] += 1
        
        persons_data.append({
            'box': (x1, y1, x2, y2),
            'status': status,
            'color': color,
            'has_helmet': has_helmet,
            'helmet_conf': max_helmet_conf,
            'helmet_box': helmet_box,
            'has_vest': has_vest,
            'vest_conf': max_vest_conf,
            'vest_box': vest_box
        })
    
    fps = fps_counter.fps if fps_counter else 0.0
    return persons_data, counts, fps

def draw_results(frame, persons_data, counts, fps=0.0):
    """Draw bounding boxes, equipment overlays, and safety statistics"""
    output = frame.copy()
    
    # Draw individual person detections
    for p in persons_data:
        x1, y1, x2, y2 = p['box']
        color = p['color']
        status = p['status']
        
        # Main person bounding box
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        
        # Details label
        details = []
        if p['has_helmet']:
            details.append(f"H:{p['helmet_conf']:.2f}")
        if p['has_vest']:
            details.append(f"V:{p['vest_conf']:.2f}")
        
        detail_str = f" [{', '.join(details)}]" if details else ""
        label = f"{status}{detail_str}"
        
        # Label banner
        (text_w, text_h), baseline = cv2.getTextSize(label, DISPLAY_FONT, 0.55, 2)
        cv2.rectangle(output, (x1, max(0, y1 - text_h - 10)), (x1 + text_w + 12, max(text_h + 10, y1)), color, -1)
        cv2.putText(output, label, (x1 + 6, max(text_h + 2, y1 - 5)), DISPLAY_FONT, 0.55, (0, 0, 0), 2)
        
        # Draw equipment inner boxes
        if p['has_helmet'] and p['helmet_box']:
            hx1, hy1, hx2, hy2 = p['helmet_box']
            cv2.rectangle(output, (hx1, hy1), (hx2, hy2), COLOR_HELMET_BOX, 2)
        
        if p['has_vest'] and p['vest_box']:
            vx1, vy1, vx2, vy2 = p['vest_box']
            cv2.rectangle(output, (vx1, vy1), (vx2, vy2), COLOR_VEST_BOX, 2)
    
    # Draw stats overlay dashboard
    panel_w = 260
    panel_h = 165
    overlay = output.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.75, output, 0.25, 0, output)
    cv2.rectangle(output, (10, 10), (10 + panel_w, 10 + panel_h), (80, 80, 80), 1)
    
    # Text lines
    lines = [
        (f"SAFETY MONITOR", (255, 255, 255), 0.6, 2),
        (f"Persons Detected: {counts['total']}", COLOR_INFO, 0.5, 1),
        (f"SAFE (Both Gear): {counts['safe']}", COLOR_SAFE, 0.5, 1),
        (f"Vest Only: {counts['vest_only']}", COLOR_VEST_ONLY, 0.5, 1),
        (f"Helmet Only: {counts['helmet_only']}", COLOR_HELMET_ONLY, 0.5, 1),
        (f"UNSAFE (No Gear): {counts['unsafe']}", COLOR_UNSAFE, 0.5, 1),
    ]
    if fps > 0:
        lines.insert(1, (f"FPS: {fps:.1f}", (0, 200, 255), 0.5, 1))
    
    y = 32
    for text, text_col, scale, thick in lines:
        cv2.putText(output, text, (20, y), DISPLAY_FONT, scale, text_col, thick)
        y += 20
    
    return output

def process_single_image(image_path, output_path=None, conf=DEFAULT_CONFIDENCE, show=True):
    """Process a single image file"""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Unable to load image at {image_path}")
        return False
    
def process_single_image(image_path, output_path=None, conf=DEFAULT_CONFIDENCE, show=True, dip_opts=None):
    """Process a single image file with optional DIP modules"""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Unable to load image at {image_path}")
        return False
    
    dip_opts = dip_opts or {}
    enhanced_frame = frame
    enh_time = 0.0

    # DIP Feature A: Optional Image Enhancement
    if dip_opts.get("enhance"):
        method = dip_opts["enhance"]
        gamma = dip_opts.get("gamma", 0.6)
        clip = dip_opts.get("clahe_clip", 2.5)
        enhanced_frame, enh_time = enhance_image(frame, method=method, gamma=gamma, clip_limit=clip)
        print(f"  [DIP Feature A] Applied {method.upper()} enhancement in {enh_time:.1f}ms")

    # Core YOLO detection (run on enhanced or original)
    detection_input = enhanced_frame if dip_opts.get("enhance") else frame
    persons_data, counts, _ = process_frame(detection_input, conf=conf)
    annotated = draw_results(detection_input, persons_data, counts)
    
    # DIP Feature B: Optional Classical Vest Color Segmentation
    seg_result = None
    if dip_opts.get("segment"):
        color_preset = dip_opts.get("vest_color", "all")
        seg_result = segment_vest_colors(detection_input, color_preset=color_preset)
        match_res = match_segmentation_with_yolo(seg_result["candidates"], persons_data)
        annotated = draw_segmentation_overlay(annotated, seg_result, match_res)
        print(f"  [DIP Feature B] Found {len(seg_result['candidates'])} vest color candidates | Matched YOLO Vests: {match_res['matched_count']}/{match_res['total_yolo_vests']} ({match_res['match_rate']}%) in {seg_result['time_ms']:.1f}ms")

    # DIP Feature C: Optional Classical Edge & Contour Analysis
    edge_map = None
    if dip_opts.get("edges"):
        edge_method = dip_opts["edges"]
        if edge_method == "canny":
            edge_map = detect_edges_canny(detection_input)
        elif edge_method == "sobel":
            edge_map = detect_edges_sobel(detection_input)["magnitude"]
        elif edge_method == "laplacian":
            edge_map = detect_edges_laplacian(detection_input)
            
        edge_insp = inspect_all_detections(detection_input, persons_data)
        print(f"  [DIP Feature C] {edge_method.upper()} edge analysis: inspected {edge_insp['total_regions_inspected']} PPE detection crops in {edge_insp['time_ms']:.1f}ms")

    # DIP Metrics Report
    if dip_opts.get("metrics"):
        orig_q = compute_image_quality_report(frame)
        print("  [DIP Metrics - Original]:", orig_q)
        if dip_opts.get("enhance"):
            enh_q = compute_image_quality_report(enhanced_frame)
            print("  [DIP Metrics - Enhanced]:", enh_q)

    # DIP Comparison Grid
    final_output = annotated
    if dip_opts.get("compare"):
        seg_mask = seg_result["morph_mask"] if seg_result else None
        final_output = create_dip_comparison_grid(
            original=frame,
            enhanced=enhanced_frame if dip_opts.get("enhance") else None,
            segmented=seg_mask,
            edges=edge_map
        )

    print(f"\nResults for {os.path.basename(image_path)}:")
    print(f"  Total Persons: {counts['total']}")
    print(f"  Safe: {counts['safe']} | Vest Only: {counts['vest_only']} | Helmet Only: {counts['helmet_only']} | Unsafe: {counts['unsafe']}")
    
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, final_output)
        print(f"  Saved output to: {os.path.abspath(output_path)}")
    
    if show:
        h, w = final_output.shape[:2]
        if w > MAX_DISPLAY_WIDTH:
            scale = MAX_DISPLAY_WIDTH / w
            display_img = cv2.resize(final_output, (MAX_DISPLAY_WIDTH, int(h * scale)))
        else:
            display_img = final_output
        cv2.imshow("Safety Detection", display_img)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return True

def process_video_or_camera(source, output_path=None, conf=DEFAULT_CONFIDENCE, show=True, dip_opts=None):
    """Process video file or webcam stream with optional DIP modules"""
    is_cam = False
    try:
        cam_idx = int(source)
        cap = cv2.VideoCapture(cam_idx)
        is_cam = True
    except ValueError:
        cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        if is_cam:
            print("\n" + "="*60)
            print("❌ Unable to open camera source:", source)
            print("Note: On macOS, terminal/IDE apps require camera permission.")
            print("To grant camera permission: System Settings > Privacy & Security > Camera")
            print("Alternatively, test using images or video:")
            print("  python safety_detection.py --source Q1/test/images")
            print("  python safety_detection.py --source Q1/test/images/000047_jpg.rf.33b6e252e12893e63694b18fc4e0aa0f.jpg")
            print("="*60 + "\n")
        else:
            print(f"Error: Unable to open video source: {source}")
        return False
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    
    fps_counter = FPSCounter()
    writer = None
    dip_opts = dip_opts or {}
    
    print(f"Starting detection on source: {source} (Press 'q' to quit)...")
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Optional DIP Feature A Enhancement
            detection_frame = frame
            if dip_opts.get("enhance"):
                detection_frame, _ = enhance_image(
                    frame,
                    method=dip_opts["enhance"],
                    gamma=dip_opts.get("gamma", 0.6),
                    clip_limit=dip_opts.get("clahe_clip", 2.5)
                )

            persons_data, counts, fps = process_frame(detection_frame, fps_counter, conf=conf)
            annotated = draw_results(detection_frame, persons_data, counts, fps)
            
            # Optional DIP Feature B Segmentation overlay
            if dip_opts.get("segment"):
                seg_res = segment_vest_colors(detection_frame, color_preset=dip_opts.get("vest_color", "all"))
                annotated = draw_segmentation_overlay(annotated, seg_res)

            if output_path and writer is None:
                h, w = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
                writer = cv2.VideoWriter(output_path, fourcc, 20.0, (w, h))
            
            if writer:
                writer.write(annotated)
            
            if show:
                h, w = annotated.shape[:2]
                if w > MAX_DISPLAY_WIDTH:
                    scale = MAX_DISPLAY_WIDTH / w
                    display_frame = cv2.resize(annotated, (MAX_DISPLAY_WIDTH, int(h * scale)))
                else:
                    display_frame = annotated
                cv2.imshow("Safety Detection System", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
            print(f"Video saved to: {output_path}")
        if show:
            cv2.destroyAllWindows()
    return True

def main():
    parser = argparse.ArgumentParser(description="Safety Equipment Detection (Helmet & Vest) with Optional Digital Image Processing (DIP)")
    parser.add_argument("--source", type=str, default="0",
                        help="Input source: '0' for webcam, path to image/video file, or directory of images")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE,
                        help=f"Detection confidence threshold (default: {DEFAULT_CONFIDENCE})")
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save annotated output (file or directory)")
    parser.add_argument("--no-show", "--headless", action="store_true",
                        help="Run without displaying OpenCV window (headless mode)")

    # Optional Digital Image Processing (DIP) Arguments
    parser.add_argument("--dip-enhance", type=str, choices=["none", "clahe", "gamma", "gaussian", "median", "combined"],
                        default=None, help="[DIP Feature A] Apply classical image enhancement prior to detection")
    parser.add_argument("--dip-gamma", type=float, default=0.6,
                        help="[DIP Feature A] Gamma correction exponent (default: 0.6)")
    parser.add_argument("--dip-clahe-clip", type=float, default=2.5,
                        help="[DIP Feature A] CLAHE clipLimit (default: 2.5)")
    parser.add_argument("--dip-segment", action="store_true",
                        help="[DIP Feature B] Enable classical HSV/morphology vest color segmentation")
    parser.add_argument("--dip-vest-color", type=str, choices=["all", "yellow", "orange"], default="all",
                        help="[DIP Feature B] Target vest color for classical segmentation")
    parser.add_argument("--dip-edges", type=str, choices=["canny", "sobel", "laplacian"], default=None,
                        help="[DIP Feature C] Enable classical edge detection and contour inspection")
    parser.add_argument("--dip-metrics", action="store_true",
                        help="Print quantitative DIP metrics report (brightness, contrast, entropy)")
    parser.add_argument("--dip-compare", action="store_true",
                        help="Assemble and save 4-panel multi-stage DIP comparison grid")
    args = parser.parse_args()

    show = not args.no_show
    source = args.source

    dip_opts = {
        "enhance": args.dip_enhance,
        "gamma": args.dip_gamma,
        "clahe_clip": args.dip_clahe_clip,
        "segment": args.dip_segment,
        "vest_color": args.dip_vest_color,
        "edges": args.dip_edges,
        "metrics": args.dip_metrics,
        "compare": args.dip_compare
    }

    # Check if directory of images
    if os.path.isdir(source):
        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(source, ext)))
        
        if not image_files:
            print(f"No images found in directory: {source}")
            return
        
        out_dir = args.save or os.path.join("runs", "output_results")
        os.makedirs(out_dir, exist_ok=True)
        print(f"Processing {len(image_files)} images from '{source}' -> saving to '{out_dir}'...")
        
        for img_p in sorted(image_files):
            out_file = os.path.join(out_dir, os.path.basename(img_p))
            process_single_image(img_p, output_path=out_file, conf=args.conf, show=False, dip_opts=dip_opts)
        print(f"\nAll images processed and saved to {os.path.abspath(out_dir)}")
        return

    # Check if single image file
    valid_img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    if os.path.isfile(source) and os.path.splitext(source)[1].lower() in valid_img_exts:
        out_path = args.save
        if not out_path:
            base, ext = os.path.splitext(source)
            out_path = f"{base}_detected{ext}"
        process_single_image(source, output_path=out_path, conf=args.conf, show=show, dip_opts=dip_opts)
        return

    # Video file or camera
    process_video_or_camera(source, output_path=args.save, conf=args.conf, show=show, dip_opts=dip_opts)

if __name__ == "__main__":
    main()
