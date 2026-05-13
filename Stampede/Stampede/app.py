import threading
import time
import random
import numpy as np
from flask import Flask, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import cv2

app  = Flask(__name__)
CORS(app)
model = YOLO("yolov8s.pt")

# ── shared state ──────────────────────────────────────────────────
state = {
    "detected":   0,
    "estimated":  0,
    "density":    0.0,
    "risk_level": "SAFE",
    "frame":      0,
    "timestamp":  time.time(),
    "capacity":   100,
}
history  = []
import sys
VIDEO = sys.argv[1] if len(sys.argv) > 1 else "crowd.mp4"
# ── Density Estimator ─────────────────────────────────────────────
def estimate_crowd(detected, boxes, frame_area):
    if detected == 0 or not boxes:
        return 0
    covered = sum(
        (int(b.xyxy[0][2]) - int(b.xyxy[0][0])) *
        (int(b.xyxy[0][3]) - int(b.xyxy[0][1]))
        for b in boxes
    )
    ratio = covered / frame_area
    if   ratio > 0.35: boost = 1 + ratio * 4.0
    elif ratio > 0.20: boost = 1 + ratio * 2.5
    elif ratio > 0.10: boost = 1 + ratio * 1.5
    else:              boost = 1.0
    return int(detected * boost)
# ── Smart Risk Classifier (same logic as crowd_detection.py) ──────
class SmartRiskClassifier:
    def __init__(self, frame_w, frame_h):
        self.frame_area = frame_w * frame_h
        from collections import deque
        self.history = deque(maxlen=5)

    def classify(self, boxes):
        if not boxes:
            self.history.append("SAFE")
            return "SAFE", 0.0

        # calculate coverage
        covered = 0
        count   = len(boxes)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            covered += (x2-x1) * (y2-y1)

        coverage = covered / self.frame_area if self.frame_area > 0 else 0

        # coverage based risk — lower thresholds for dense crowds
        if   coverage < 0.05: cov_risk = "SAFE"
        elif coverage < 0.15: cov_risk = "WARNING"
        else:                 cov_risk = "CRITICAL"

        # count based risk
       # count based risk — relative to frame size
        if   self.frame_area > 500000:  # large/wide angle camera
            safe_count = 20
            warn_count = 40
        elif self.frame_area > 200000:  # medium camera
            safe_count = 15
            warn_count = 30
        else:                            # close up camera
            safe_count = 8
            warn_count = 20

        if   count < safe_count: cnt_risk = "SAFE"
        elif count < warn_count: cnt_risk = "WARNING"
        else:                    cnt_risk = "CRITICAL"

        # always take the WORSE of the two
        rank  = {"SAFE":0, "WARNING":1, "CRITICAL":2}
        final = cnt_risk if rank[cnt_risk] >= rank[cov_risk] else cov_risk

        # smooth over last 15 frames to avoid flickering
        self.history.append(final)
        smoothed = max(
            ["SAFE", "WARNING", "CRITICAL"],
            key=lambda r: self.history.count(r)
        )
        return smoothed, round(coverage * 100, 2)
      


def classify_zone(count_offset, base_coverage):
    c = base_coverage + count_offset
    if c < 15:   return "SAFE"
    if c < 35:   return "WARNING"
    return "CRITICAL"


# ── background video thread ────────────────────────────────────────
def process_video():
    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        print(f"⚠️  {VIDEO} not found — using simulation")
        simulate()
        return

    print(f"🎥  Processing {VIDEO} for live API…")
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    clf = SmartRiskClassifier(w, h)

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop video
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results  = model(
                frame,
                classes=[0],
                conf=0.15,        # same as crowd_detection.py
                iou=0.3,
                verbose=False
            )[0]
            detected = len(results.boxes)
            risk, density = clf.classify(results.boxes)  # no detected arg
            # ── annotate frame and save for streaming ─────────────────────────
            state.update({
                "detected":   detected,
                "estimated":  detected,
                "density":    density,
                "risk_level": risk,
                "frame":      state["frame"] + 1,
                "timestamp":  time.time(),
            })
            entry = {
                "detected": detected,
                "density":  density,
                "risk":     risk,
                "ts":       time.time()
            }
            history.append(entry)
            if len(history) > 30:
                history.pop(0)
            time.sleep(0.1)


def simulate():
    """Fallback if no video found."""
    coverage = 10.0
    while True:
        coverage = max(0, min(80, coverage + random.uniform(-3, 4)))
        risk = ("SAFE" if coverage < 15
                else "WARNING" if coverage < 35
                else "CRITICAL")
        state.update({
            "detected":   int(coverage / 5),
            "estimated":  int(coverage / 3),
            "density":    round(coverage, 1),
            "risk_level": risk,
            "frame":      state["frame"] + 1,
            "timestamp":  time.time(),
        })
        history.append({
            "density": coverage, "risk": risk, "ts": time.time()
        })
        if len(history) > 30:
            history.pop(0)
        time.sleep(1)


# ── API routes ────────────────────────────────────────────────────
@app.route("/api/status")
def status():
    return jsonify(state)

@app.route("/api/history")
def get_history():
    return jsonify(history)

@app.route("/api/zones")
def zones():
    base = state["density"]
    def zone(name, offset):
        d    = round(max(0, base + offset + random.uniform(-2, 2)), 1)
        risk = ("SAFE" if d < 15 else "WARNING" if d < 35 else "CRITICAL")
        return {"zone": name, "density": d, "risk_level": risk,
                "count": state["detected"], "frame": state["frame"]}
    return jsonify([
        zone("Zone A — Main Gate",   0),
        zone("Zone B — Platform 1", -5),
        zone("Zone C — Concourse",  +8),
        zone("Zone D — Exit Tunnel",-10),
    ])

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "uptime": time.time()})


# ── start ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    t = threading.Thread(target=process_video, daemon=True)
    t.start()
    print("\n✅  API running at http://localhost:5000")
    print("   Test: http://localhost:5000/api/status\n")
    app.run(debug=False, port=5000)