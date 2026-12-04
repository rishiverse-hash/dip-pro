import cv2
import numpy as np
from ultralytics import YOLO
import os
import time
# Load models
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(SCRIPT_DIR, "Q1", "runs", "detect", "vest_helmet_final", "weights", "best.pt")
VEST_MODEL_PATH = os.environ.get("VEST_MODEL_PATH", DEFAULT_MODEL_PATH)
if not os.path.exists(VEST_MODEL_PATH):
    # Try current working directory fallback
    alt_path = os.path.join("Q1", "runs", "detect", "vest_helmet_final", "weights", "best.pt")
    if os.path.exists(alt_path):
        VEST_MODEL_PATH = alt_path
    else:
        print(f"Error: Vest model not found at {os.path.abspath(VEST_MODEL_PATH)}")
        exit(1)

vest_model = YOLO(VEST_MODEL_PATH)
person_model_path = os.path.join(SCRIPT_DIR, 'yolov8n.pt')
person_model = YOLO(person_model_path if os.path.exists(person_model_path) else 'yolov8n.pt')  # For person detection

# Configuration
DETECTION_CONFIDENCE = 0.6  # Increased confidence threshold
DISPLAY_FONT = cv2.FONT_HERSHEY_SIMPLEX
MAX_DISPLAY_WIDTH = 800  # Max width for display

# Colors
COLOR_VEST = (0, 255, 0)      # Green
COLOR_NO_VEST = (0, 0, 255)   # Red
COLOR_INFO = (0, 255, 255)    # Yellow for info text
COLOR_FPS = (255, 255, 0)     # Cyan for FPS
COLOR_CONF = (255, 255, 255)  # White for confidence text

class FPS_counter:
    def __init__(self):
        self.prev_time = 0
        self.curr_time = 0
        self.fps = 0
    
    def update(self):
        self.curr_time = time.time()
        if self.prev_time > 0:  # Skip first frame
            self.fps = 1 / (self.curr_time - self.prev_time)
        self.prev_time = self.curr_time
        return self.fps

def process_frame(frame, fps_counter):
    """Process each frame and return results"""
    fps_counter.update()
    
    # Detect persons
    person_results = person_model(frame, classes=[0], conf=DETECTION_CONFIDENCE, verbose=False)
    person_boxes = person_results[0].boxes.xyxy.cpu().numpy().astype(int)
    
    vest_status = []
    vest_count = 0
    
    for box in person_boxes:
        x1, y1, x2, y2 = box
        
        # Create a crop for vest detection
        person_crop = frame[y1:y2, x1:x2]
        
        # Skip very small crops (distant people)
        if person_crop.size == 0 or min(person_crop.shape[:2]) < 20:
            continue
            
        # Check for vest
        vest_results = vest_model(person_crop, conf=DETECTION_CONFIDENCE, verbose=False)
        max_vest_conf = 0.0
        
        # Check only for vest class (class 2)
        for box in vest_results[0].boxes:
            if int(box.cls) == 2:  # Vest class
                conf = float(box.conf.item())
                if conf > max_vest_conf:  
                    max_vest_conf = conf
        
        has_vest = max_vest_conf > 0
        if has_vest:
            vest_count += 1
        
        vest_status.append({
            'box': (x1, y1, x2, y2),
            'vest': has_vest,
            'vest_conf': max_vest_conf
        })
    
    return vest_status, len(vest_status), vest_count, fps_counter.fps

def draw_results(frame, results, total_persons, vest_count, fps):
    """Draw all information on the frame with single box per person"""
    # Draw person boxes and vest status
    for person in results:
        x1, y1, x2, y2 = person['box']
        color = COLOR_VEST if person['vest'] else COLOR_NO_VEST
        
        # Draw single bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Prepare status text
        if person['vest']:
            status_text = f"Vest: {person['vest_conf']:.2f}"
        else:
            status_text = "No Vest"
        
        # Calculate text size for background
        text_size = cv2.getTextSize(status_text, DISPLAY_FONT, 0.6, 2)[0]
        text_width = text_size[0] + 10
        
        # Draw text background
        cv2.rectangle(frame, (x1, y1-30), (x1 + text_width, y1), color, -1)
        
        # Draw status text
        cv2.putText(frame, status_text, (x1+5, y1-10), 
                   DISPLAY_FONT, 0.6, (0, 0, 0), 2)
    
    # Draw information panel
    info_y = 30
    line_height = 30
    
    # FPS counter
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, info_y), 
               DISPLAY_FONT, 0.7, COLOR_FPS, 2)
    info_y += line_height
    
    # Person count
    cv2.putText(frame, f"Total Persons: {total_persons}", (10, info_y), 
               DISPLAY_FONT, 0.7, COLOR_INFO, 2)
    info_y += line_height
    
    # Vest count
    cv2.putText(frame, f"With Vests: {vest_count}", (10, info_y), 
               DISPLAY_FONT, 0.7, COLOR_VEST, 2)
    info_y += line_height
    
    # No vest count
    cv2.putText(frame, f"Without Vests: {total_persons - vest_count}", (10, info_y), 
               DISPLAY_FONT, 0.7, COLOR_NO_VEST, 2)
    
    return frame

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Only Vest Detection using YOLOv8")
    parser.add_argument("--source", type=str, default="0",
                        help="Input source: '0' for webcam, image path, video path, or directory")
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save annotated output")
    parser.add_argument("--no-show", "--headless", action="store_true",
                        help="Run without GUI display")
    args = parser.parse_args()

    show = not args.no_show
    source = args.source

    # Check if single image
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    if os.path.isfile(source) and os.path.splitext(source)[1].lower() in valid_exts:
        frame = cv2.imread(source)
        if frame is None:
            print(f"Error: Unable to load image {source}")
            return
        fps_counter = FPS_counter()
        results, total_persons, vest_count, fps = process_frame(frame, fps_counter)
        frame = draw_results(frame, results, total_persons, vest_count, fps)
        print(f"Results: Total Persons={total_persons}, With Vests={vest_count}, Without Vests={total_persons-vest_count}")
        out_path = args.save or f"{os.path.splitext(source)[0]}_vest_detected.jpg"
        cv2.imwrite(out_path, frame)
        print(f"Saved to: {os.path.abspath(out_path)}")
        if show:
            cv2.imshow("Vest Detection System", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    # Video or webcam
    is_cam = False
    try:
        cam_idx = int(source)
        cap = cv2.VideoCapture(cam_idx)
        is_cam = True
    except ValueError:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        if is_cam:
            print("❌ Unable to open camera 0. On macOS, ensure camera permission is granted or test using:")
            print("   python OnlyVestDetection.py --source Q1/test/images/000047_jpg.rf.33b6e252e12893e63694b18fc4e0aa0f.jpg")
        else:
            print(f"Error: Unable to open video source: {source}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    
    fps_counter = FPS_counter()
    writer = None
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            results, total_persons, vest_count, fps = process_frame(frame, fps_counter)
            frame = draw_results(frame, results, total_persons, vest_count, fps)
            
            if args.save and writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(args.save, fourcc, 20.0, (w, h))
            if writer:
                writer.write(frame)
                
            if show:
                if frame.shape[1] > MAX_DISPLAY_WIDTH:
                    scale = MAX_DISPLAY_WIDTH / frame.shape[1]
                    display_frame = cv2.resize(frame, (MAX_DISPLAY_WIDTH, int(frame.shape[0] * scale)))
                else:
                    display_frame = frame
                cv2.imshow("Vest Detection System", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
