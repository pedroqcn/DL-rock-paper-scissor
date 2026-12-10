# HOW TO RUN: 
# Game mode (default):
#    python -m demo.game                       # stub predictor, no model needed
#    python -m demo.game --checkpoint checkpoints/baseline.pt --model cnn.model:GestureCNN
#
#    SPACE = capture and play a round, Q = quit.
#    For testing the basics, the computers move is chosen before the capture. 
# Add --live for a continuous label. Add --save-crops DIR to collect labeled hand crops with R/P/S.
# Live-trial mode (logs the webcam trials to CSV):
#     python -m demo.game --checkpoint ... --model ... --trial-log results/live_trials.csv \
#         --condition normal --tester darius
# 
#     Hold the gesture in the square and press R / P / S to record what you INTENDED
#     to show, the frame is captured and classified, and one CSV row is written with
#     the intended gesture, the prediction, and the response time.
import argparse
import csv
import os
import random
import time

import cv2

from demo.predictor import CLASS_NAMES, CheckpointPredictor, StubPredictor

# winner table: BEATS[a] is the move that a beats
BEATS = {0: 2, 1: 0, 2: 1}  # rock beats scissors, paper beats rock, scissors beats paper
KEY_TO_LABEL = {ord("r"): 0, ord("p"): 1, ord("s"): 2}
DEFAULT_ROI_FRAC = 0.55


def round_outcome(player, computer):
    if player == computer:
        return "draw"
    return "win" if BEATS[player] == computer else "lose"


def square_roi(frame_shape, frac=DEFAULT_ROI_FRAC):
    h, w = frame_shape[:2]
    side = max(1, int(min(h, w) * frac))
    return (w - side) // 2, (h - side) // 2, side


def open_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera {index}. On macOS, give Terminal/VS Code camera "
            "permission (System Settings > Privacy & Security > Camera), or try --camera 1."
        )
    return cap


def draw_text(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", help="path to the trained checkpoint (.pt)")
    ap.add_argument("--model", help="model class as 'module:ClassName', e.g. cnn.model:GestureCNN")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--live", action="store_true", help="Display the prediction on every camera frame.")
    ap.add_argument("--roi-frac", type=float, default=DEFAULT_ROI_FRAC,
                    help="Side of the hand square as a fraction of the shorter camera dimension (default: 0.55).")
    ap.add_argument("--save-crops", metavar="DIR",
                    help="Save R/P/S-labeled hand crops by gesture. Trial log defaults to DIR/trials.csv.")
    ap.add_argument("--trial-log", help="CSV path; enables live-trial mode")
    ap.add_argument("--condition", default="normal", help="normal / dim / cluttered (trial mode)")
    ap.add_argument("--tester", default="", help="who is doing the trial (trial mode)")
    args = ap.parse_args()
    if not 0 < args.roi_frac <= 1:
        ap.error("--roi-frac must be greater than 0 and at most 1")
    if args.save_crops and not args.trial_log:
        args.trial_log = os.path.join(args.save_crops, "trials.csv")

    if args.checkpoint:
        if not args.model:
            raise SystemExit("--model is required with --checkpoint")
        predictor = CheckpointPredictor(args.checkpoint, args.model)
        print(f"Loaded {args.checkpoint} on {predictor.device}")
    else:
        predictor = StubPredictor()
        print("No checkpoint given: using the random stub predictor.")

    trial_writer = None
    if args.trial_log:
        os.makedirs(os.path.dirname(args.trial_log) or ".", exist_ok=True)
        new_file = not os.path.exists(args.trial_log)
        trial_file = open(args.trial_log, "a", newline="")
        trial_writer = csv.writer(trial_file)
        if new_file:
            trial_writer.writerow(["timestamp", "tester", "condition", "intended", "predicted",
                                   "correct", "confidence", "latency_ms"])

    cap = open_camera(args.camera)
    score = {"win": 0, "lose": 0, "draw": 0}
    computer = random.randrange(3)  
    last_lines = ["SPACE: play   Q: quit" if not trial_writer else "R/P/S: record trial   Q: quit"]
    window = "Rock Paper Scissors"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera returned no frame.")
                break
            frame = cv2.flip(frame, 1)  
            x0, y0, side = square_roi(frame.shape, args.roi_frac)
            crop = frame[y0:y0 + side, x0:x0 + side].copy()
            frame_prediction = predictor.predict(crop) if args.live else None

            view = frame.copy()
            cv2.rectangle(view, (x0, y0), (x0 + side, y0 + side), (0, 220, 255), 3)
            draw_text(view, "Hold your hand inside the square", (x0, y0 - 12), 0.6)
            if not trial_writer:
                draw_text(view, f"You {score['win']}  CPU {score['lose']}  Draw {score['draw']}",
                          (15, 35), 0.8)
            if frame_prediction is not None:
                live_label, live_probs, _ = frame_prediction
                title = "Live" if args.checkpoint else "Live (random stub)"
                draw_text(view, f"{title}: {CLASS_NAMES[live_label]} ({live_probs[live_label]:.0%})", (15, 65))
            for i, line in enumerate(last_lines):
                draw_text(view, line, (15, view.shape[0] - 20 - 30 * (len(last_lines) - 1 - i)), 0.7)
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            if trial_writer and key in KEY_TO_LABEL:
                intended = KEY_TO_LABEL[key]
                label, probs, latency = frame_prediction or predictor.predict(crop)
                if args.save_crops:
                    gesture_dir = os.path.join(args.save_crops, CLASS_NAMES[intended])
                    os.makedirs(gesture_dir, exist_ok=True)
                    image_name = f"{time.time_ns()}_pred-{CLASS_NAMES[label]}.png"
                    image_path = os.path.join(gesture_dir, image_name)
                    if not cv2.imwrite(image_path, crop):
                        raise OSError(f"Could not save the labeled crop to {image_path}")
                trial_writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), args.tester, args.condition,
                                       CLASS_NAMES[intended], CLASS_NAMES[label], int(label == intended),
                                       f"{probs[label]:.4f}", f"{latency:.2f}"])
                trial_file.flush()
                mark = "correct" if label == intended else "WRONG"
                last_lines = [f"intended {CLASS_NAMES[intended]} -> predicted {CLASS_NAMES[label]} "
                              f"({probs[label]:.0%}, {latency:.0f} ms) {mark}",
                              "R/P/S: record trial   Q: quit"]

            elif not trial_writer and key == ord(" "):
                label, probs, latency = frame_prediction or predictor.predict(crop)
                outcome = round_outcome(label, computer)
                score[outcome] += 1
                last_lines = [f"You: {CLASS_NAMES[label]} ({probs[label]:.0%})   "
                              f"CPU: {CLASS_NAMES[computer]}   -> {outcome.upper()}",
                              f"{latency:.0f} ms   SPACE: next round   Q: quit"]
                computer = random.randrange(3)  
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if trial_writer:
            trial_file.close()


if __name__ == "__main__":
    main()
