import cv2
import argparse
import numpy as np
from collections import deque
from ultralytics import YOLO
import threading
import time

# ── shared state for dashboard ────────────────────────────────────
shared_state = {
    "detected":   0,
    "estimated":  0,
    "risk_level": "SAFE",
    "density":    0.0,
    "frame":      0,
    "timestamp":  time.time(),
}

# ── colours ───────────────────────────────────────────────────────
GREEN  = (0, 200,   0)
ORANGE = (0, 140, 255)
RED    = (0,   0, 220)
BLACK  = (0,   0,   0)
BLUE   = (255, 100,   0)

# ══════════════════════════════════════════════════════════════════
# SMART RISK CLASSIFIER
# Instead of adaptive (which gets fooled by already-crowded video)
# we use ABSOLUTE density ratios based on space per person
# ══════════════════════════════════════════════════════════════════
class SmartRiskClassifier:
    """
    Uses the RATIO of people to frame area
    not just raw count.
    A frame packed with bodies = CRITICAL
    regardless of what the first 5 seconds showed.
    """
    def __init__(self, frame_w, frame_h):
        self.frame_area   = frame_w * frame_h
        # typical person bounding box in video ≈ 6000–15000 px²
        self.avg_person_area = 8000
        # thresholds based on % of frame covered by people
        # SAFE     → bodies cover less than 15% of frame
        # WARNING  → bodies cover 15–35% of frame
        # CRITICAL → bodies cover more than 35% of frame
        self.safe_ratio  = 0.15
        self.warn_ratio  = 0.35
        self.history     = deque(maxlen=15)  # smooth over 15 frames

    def classify(self, detected_count, boxes):
        if detected_count == 0:
            self.history.append("SAFE")
            return "SAFE", GREEN, 0.0

        # calculate how much of frame is covered by detected bodies
        covered = 0
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            covered += (x2 - x1) * (y2 - y1)

        coverage = covered / self.frame_area

        # raw classification
        if coverage < self.safe_ratio:
            raw = "SAFE"
        elif coverage < self.warn_ratio:
            raw = "WARNING"
        else:
            raw = "CRITICAL"

        # smooth: only change if last 5 frames agree
        # prevents flickering
        self.history.append(raw)
        counts = {
            "SAFE":     self.history.count("SAFE"),
            "WARNING":  self.history.count("WARNING"),
            "CRITICAL": self.history.count("CRITICAL"),
        }
        final = max(counts, key=counts.get)

        colour = GREEN if final=="SAFE" else (ORANGE if final=="WARNING" else RED)
        return final, colour, round(coverage * 100, 1)


# ══════════════════════════════════════════════════════════════════
# DENSITY ESTIMATOR
# ══════════════════════════════════════════════════════════════════
class DensityEstimator:
    def estimate(self, detected_count, frame_area, boxes):
        if detected_count == 0:
            return 0
        box_areas = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_areas.append((x2-x1)*(y2-y1))
        if not box_areas:
            return detected_count
        covered_area   = sum(box_areas)
        coverage_ratio = covered_area / frame_area
        if coverage_ratio > 0.35:
            boost = 1 + (coverage_ratio * 4.0)
        elif coverage_ratio > 0.20:
            boost = 1 + (coverage_ratio * 2.5)
        elif coverage_ratio > 0.10:
            boost = 1 + (coverage_ratio * 1.5)
        else:
            boost = 1.0
        return int(detected_count * boost)


# ══════════════════════════════════════════════════════════════════
# FRAME ENHANCEMENT
# ══════════════════════════════════════════════════════════════════
def preprocess_frame(frame):
    lab      = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b  = cv2.split(lab)
    clahe    = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l        = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


# ══════════════════════════════════════════════════════════════════
# DENSITY BAR
# ══════════════════════════════════════════════════════════════════
def draw_density_bar(frame, coverage_pct, width):
    fill_w  = int(min(coverage_pct / 100, 1.0) * (width - 40))
    ratio   = coverage_pct / 100
    col     = GREEN if ratio < 0.15 else (ORANGE if ratio < 0.35 else RED)
    # background
    cv2.rectangle(frame, (20, 58), (width-20, 72), (40,40,40), -1)
    # fill
    cv2.rectangle(frame, (20, 58), (20+fill_w, 72), col, -1)
    # markers
    safe_x = int(0.15 * (width-40)) + 20
    warn_x = int(0.35 * (width-40)) + 20
    cv2.line(frame, (safe_x, 54), (safe_x, 74), GREEN,  2)
    cv2.line(frame, (warn_x, 54), (warn_x, 74), ORANGE, 2)
    cv2.putText(frame, "SAFE", (safe_x-15, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, GREEN,  1)
    cv2.putText(frame, "WARN", (warn_x-15, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, ORANGE, 1)
    cv2.putText(frame, f"Frame coverage: {coverage_pct:.1f}%",
                (width-220, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def run(source, model_size="s", conf=0.20, output_path="output_detected.mp4"):

    model_map  = {"n":"yolov8n.pt", "s":"yolov8s.pt", "m":"yolov8m.pt"}
    model_file = model_map.get(model_size, "yolov8s.pt")
    print(f"\n🤖  Loading: {model_file}  conf={conf}")
    model = YOLO(model_file)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open '{source}'"); return

    fps        = cap.get(cv2.CAP_PROP_FPS) or 25
    width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_area = width * height

    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    classifier = SmartRiskClassifier(width, height)
    estimator  = DensityEstimator()
    frame_idx  = 0
    max_est    = 0
    counts     = []

    print(f"🎬  Processing — press Q to quit")
    print(f"    Thresholds: SAFE < 15% coverage | WARNING < 35% | CRITICAL 35%+\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        enhanced  = preprocess_frame(frame)

        results = model(
            enhanced,
            classes=[0],
            conf=conf,
            iou=0.3,
            verbose=False,
            imgsz=640
        )[0]

        detected  = len(results.boxes)
        estimated = estimator.estimate(detected, frame_area, results.boxes)
        max_est   = max(max_est, estimated)
        counts.append(estimated)

        # ── smart classification by coverage not raw count ─────────
        label, colour, coverage_pct = classifier.classify(detected, results.boxes)

        # ── update shared state for dashboard ──────────────────────
        shared_state.update({
            "detected":   detected,
            "estimated":  estimated,
            "risk_level": label,
            "density":    coverage_pct,
            "frame":      frame_idx,
            "timestamp":  time.time(),
        })

        # ── draw bounding boxes ────────────────────────────────────
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            score = float(box.conf[0])
            cv2.rectangle(frame, (x1,y1), (x2,y2), colour, 2)
            cv2.putText(frame, f"{score:.0%}",
                        (x1, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1)

        # ── top status bar ─────────────────────────────────────────
        cv2.rectangle(frame, (0,0), (width, 95), BLACK, -1)
        line1 = (f"DETECTED:{detected}  ESTIMATED:{estimated}"
                 f"  STATUS:{label}  COVERAGE:{coverage_pct:.1f}%")
        cv2.putText(frame, line1, (10, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, colour, 2)
        draw_density_bar(frame, coverage_pct, width)

        writer.write(frame)
        cv2.imshow("CrowdSafe — Smart Risk Detection  (Q=quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    avg = np.mean(counts) if counts else 0
    print(f"\n{'='*55}")
    print(f"  ✅  Done!")
    print(f"  🎞️   Frames          : {frame_idx}")
    print(f"  👥  Max estimated   : {max_est}")
    print(f"  📊  Avg estimated   : {avg:.1f}")
    print(f"  💾  Saved to        : {output_path}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video",  help="Path to video file")
    group.add_argument("--webcam", action="store_true")
    parser.add_argument("--model", default="s", choices=["n","s","m"])
    parser.add_argument("--conf",  type=float, default=0.20)
    args   = parser.parse_args()
    source = 0 if args.webcam else args.video
    run(source, model_size=args.model, conf=args.conf)