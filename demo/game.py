# HOW TO RUN: 
# Game mode (default):
#    python -m demo.game                       # stub predictor, no model needed
#    python -m demo.game --checkpoint checkpoints/baseline.pt --model cnn.model:GestureCNN
#
#    SPACE = capture and play a round, Q = quit.
#    For testing the basics, the computers move is chosen before the capture. 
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


def round_outcome(player, computer):
    if player == computer:
        return "draw"
    return "win" if BEATS[player] == computer else "lose"


def square_roi(frame_shape, frac=0.55):
    h, w = frame_shape[:2]
    side = int(min(h, w) * frac)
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
    ap.add_argument("--trial-log", help="CSV path; enables live-trial mode")
    ap.add_argument("--condition", default="normal", help="normal / dim / cluttered (trial mode)")
    ap.add_argument("--tester", default="", help="who is doing the trial (trial mode)")
    args = ap.parse_args()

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
            x0, y0, side = square_roi(frame.shape)
            crop = frame[y0:y0 + side, x0:x0 + side].copy()

            view = frame.copy()
            cv2.rectangle(view, (x0, y0), (x0 + side, y0 + side), (0, 220, 255), 3)
            draw_text(view, "Hold your hand inside the square", (x0, y0 - 12), 0.6)
            if not trial_writer:
                draw_text(view, f"You {score['win']}  CPU {score['lose']}  Draw {score['draw']}",
                          (15, 35), 0.8)
            for i, line in enumerate(last_lines):
                draw_text(view, line, (15, view.shape[0] - 20 - 30 * (len(last_lines) - 1 - i)), 0.7)
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            if trial_writer and key in KEY_TO_LABEL:
                intended = KEY_TO_LABEL[key]
                label, probs, latency = predictor.predict(crop)
                trial_writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), args.tester, args.condition,
                                       CLASS_NAMES[intended], CLASS_NAMES[label], int(label == intended),
                                       f"{probs[label]:.4f}", f"{latency:.2f}"])
                trial_file.flush()
                mark = "correct" if label == intended else "WRONG"
                last_lines = [f"intended {CLASS_NAMES[intended]} -> predicted {CLASS_NAMES[label]} "
                              f"({probs[label]:.0%}, {latency:.0f} ms) {mark}",
                              "R/P/S: record trial   Q: quit"]

            elif not trial_writer and key == ord(" "):
                label, probs, latency = predictor.predict(crop)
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
