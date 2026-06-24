"""
RPi 5 Vision Tutorial: Picamera2 + OpenCV + TFLite Inference
=============================================================

Installation (run once):
    pip install ai-edge-litert requests
    # picamera2 and opencv are already installed

Model download (run once):
    python vision_tutorial.py --download-model

Usage:
    python vision_tutorial.py            # Full live inference demo
    python vision_tutorial.py --section 1  # Camera capture only
    python vision_tutorial.py --section 2  # OpenCV processing only
    python vision_tutorial.py --section 3  # TFLite inference on still image
"""

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import os
os.environ.setdefault("DISPLAY", ":0")

import cv2
import numpy as np
from picamera2 import Picamera2

# ──────────────────────────────────────────────────────────────────────────────
# TFLite import — works with both ai-edge-litert and legacy tflite_runtime
# ──────────────────────────────────────────────────────────────────────────────
try:
    from ai_edge_litert.interpreter import Interpreter
    TFLITE_AVAILABLE = True
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
        TFLITE_AVAILABLE = True
    except ImportError:
        TFLITE_AVAILABLE = False
        print("[warn] TFLite not found — Section 3 and live inference will be skipped.")
        print("       Install with: pip install ai-edge-litert\n")

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
MODEL_DIR   = Path(__file__).parent / "models"
MODEL_PATH  = MODEL_DIR / "mobilenet_v1_1.0_224_quant.tflite"
LABELS_PATH = MODEL_DIR / "imagenet_labels.txt"

MODEL_URL  = "https://storage.googleapis.com/download.tensorflow.org/models/tflite/mobilenet_v1_1.0_224_quant_and_labels.zip"
LABELS_URL = "https://storage.googleapis.com/download.tensorflow.org/models/mobilenet_v1_1.0_224_frozen.tgz"


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Picamera2 basics
# ══════════════════════════════════════════════════════════════════════════════

def section1_camera_basics():
    """
    Demonstrates how to open the Pi camera, capture a frame as a NumPy array,
    display it with OpenCV, and save a JPEG to disk.

    Key concepts:
      • Picamera2.create_preview_configuration() sets resolution & pixel format.
      • camera.capture_array() returns an (H, W, 3) uint8 RGB array.
      • OpenCV uses BGR, so we must convert with cv2.cvtColor().
    """
    print("\n── Section 1: Camera Basics ──────────────────────────────────────────")

    cam = Picamera2()
    config = cam.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    )
    cam.configure(config)
    cam.start()
    time.sleep(0.5)  # let sensor settle

    print("Press [q] to quit, [s] to save a snapshot.")

    while True:
        frame_rgb = cam.capture_array()          # shape: (480, 640, 3) RGB
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        cv2.imshow("Section 1 — Camera Feed", frame_bgr)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("s"):
            path = Path("snapshot.jpg")
            cv2.imwrite(str(path), frame_bgr)
            print(f"  Saved → {path.resolve()}")

    cam.stop()
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — OpenCV image processing
# ══════════════════════════════════════════════════════════════════════════════

def section2_opencv_processing():
    """
    Live demo of classic OpenCV operations applied to the camera stream:

      • Grayscale conversion
      • Gaussian blur (noise reduction before edge detection)
      • Canny edge detection (finds intensity gradients)
      • Contour finding (identifies blobs/shapes from edge map)
      • HSV colour masking (isolates a hue range — default: green)

    All four views are tiled into one window for easy comparison.
    """
    print("\n── Section 2: OpenCV Processing ──────────────────────────────────────")

    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    ))
    cam.start()
    time.sleep(0.5)

    # HSV range for green — adjust (H: 35–85) to track a different colour
    HSV_LOWER = np.array([35,  50,  50])
    HSV_UPPER = np.array([85, 255, 255])

    print("Press [q] to quit.")

    while True:
        frame_rgb = cam.capture_array()
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        # ── Grayscale ─────────────────────────────────────────────────────────
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  # 3-ch for tiling

        # ── Gaussian blur ──────────────────────────────────────────────────────
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)

        # ── Canny edges ────────────────────────────────────────────────────────
        edges = cv2.Canny(blurred, threshold1=50, threshold2=150)
        edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        # ── Contours on original frame ─────────────────────────────────────────
        contour_frame = frame_bgr.copy()
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Draw only contours with area > 500 px² to filter noise
        significant = [c for c in contours if cv2.contourArea(c) > 500]
        cv2.drawContours(contour_frame, significant, -1, (0, 255, 0), 2)
        label = f"Contours: {len(significant)}"
        cv2.putText(contour_frame, label, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # ── HSV colour mask ────────────────────────────────────────────────────
        hsv   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask  = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
        masked = cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask)

        # ── Tile: original | edges | contours | colour mask ────────────────────
        top    = np.hstack([frame_bgr, edges_3ch])
        bottom = np.hstack([contour_frame, masked])
        grid   = np.vstack([top, bottom])
        grid   = cv2.resize(grid, (1280, 720))

        # Labels on each quadrant
        for text, pos in [
            ("Original",     (10,  20)),
            ("Canny Edges",  (650, 20)),
            ("Contours",     (10,  380)),
            ("Green Mask",   (650, 380)),
        ]:
            cv2.putText(grid, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Section 2 — OpenCV Processing", grid)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.stop()
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — TFLite inference on a still image
# ══════════════════════════════════════════════════════════════════════════════

def _load_labels(path: Path) -> list[str]:
    """Read ImageNet labels; each line is either 'index label' or just 'label'."""
    labels = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            labels.append(parts[-1] if parts else "?")
    return labels


def _run_inference(interpreter, image_rgb: np.ndarray) -> list[tuple[float, str]]:
    """
    Resize image to model input size, quantise if needed, run inference,
    and return the top-5 (confidence, label) pairs.

    MobileNetV1 quant model:
      • input  dtype  : uint8, shape (1, 224, 224, 3)
      • output dtype  : uint8, shape (1, 1001)  — index 0 is background
    """
    input_details  = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    h, w = input_details["shape"][1], input_details["shape"][2]
    resized = cv2.resize(image_rgb, (w, h))
    batch   = np.expand_dims(resized, axis=0)

    # Quantised models expect uint8; floating-point models expect float32
    if input_details["dtype"] == np.uint8:
        batch = batch.astype(np.uint8)
    else:
        batch = (batch / 127.5 - 1.0).astype(np.float32)

    interpreter.set_tensor(input_details["index"], batch)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details["index"])[0]  # (1001,)

    # Dequantise uint8 output → probabilities in [0, 1]
    if output_details["dtype"] == np.uint8:
        scale, zero_point = output_details["quantization"]
        output = (output.astype(np.float32) - zero_point) * scale

    top5_idx = np.argsort(output)[::-1][:5]
    return [(float(output[i]), i) for i in top5_idx]


def section3_tflite_still():
    """
    Capture a single frame from the camera, run it through MobileNetV1,
    and print the top-5 ImageNet class predictions to the terminal.

    Key concepts:
      • Interpreter loads the .tflite flatbuffer model.
      • allocate_tensors() prepares input/output buffers.
      • Quantised models encode weights/activations as uint8 to reduce size
        and speed up inference on CPUs with no ML accelerator.
    """
    print("\n── Section 3: TFLite Still-Image Inference ───────────────────────────")

    if not TFLITE_AVAILABLE:
        print("  Skipped — install ai-edge-litert first.")
        return

    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        print(f"  Model not found at {MODEL_PATH}")
        print("  Run:  python vision_tutorial.py --download-model")
        return

    labels = _load_labels(LABELS_PATH)

    interpreter = Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()

    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    ))
    cam.start()
    time.sleep(0.5)

    print("Press [space] to classify, [q] to quit.")

    while True:
        frame_rgb = cam.capture_array()
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        cv2.imshow("Section 3 — Press SPACE to classify", frame_bgr)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord(" "):
            t0 = time.perf_counter()
            results = _run_inference(interpreter, frame_rgb)
            ms = (time.perf_counter() - t0) * 1000
            print(f"\n  Inference time: {ms:.1f} ms")
            print("  Top-5 predictions:")
            for rank, (conf, idx) in enumerate(results, 1):
                name = labels[idx] if idx < len(labels) else f"class_{idx}"
                print(f"    {rank}. {name:<40} {conf*100:5.1f}%")

    cam.stop()
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════════════════
# LIVE DEMO — Camera + OpenCV overlay + continuous TFLite inference
# ══════════════════════════════════════════════════════════════════════════════

def live_inference_demo():
    """
    Combines all three sections into a single live pipeline:

      1. Picamera2 captures frames at ~30 fps.
      2. Canny edge overlay is drawn on each frame.
      3. TFLite MobileNetV1 classifies every Nth frame (throttled to avoid
         saturating the CPU) and the top prediction is shown on-screen.

    Controls:
      [q]   quit
      [+/-] increase / decrease inference throttle
      [e]   toggle edge overlay
    """
    print("\n── Live Demo: Camera + OpenCV + TFLite ───────────────────────────────")

    if not TFLITE_AVAILABLE or not MODEL_PATH.exists():
        print("  TFLite model missing — running camera + OpenCV only.")

    labels = _load_labels(LABELS_PATH) if LABELS_PATH.exists() else []

    interpreter = None
    if TFLITE_AVAILABLE and MODEL_PATH.exists():
        interpreter = Interpreter(model_path=str(MODEL_PATH))
        interpreter.allocate_tensors()

    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    ))
    cam.start()
    time.sleep(0.5)

    infer_every  = 10   # run inference every N frames
    show_edges   = True
    frame_count  = 0
    top_label    = "—"
    top_conf     = 0.0
    infer_ms     = 0.0
    fps_timer    = time.perf_counter()
    fps          = 0.0

    print("Controls: [q] quit  [e] edges  [+] more inference  [-] less inference")

    while True:
        frame_rgb = cam.capture_array()
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        frame_count += 1

        # ── FPS ────────────────────────────────────────────────────────────────
        now = time.perf_counter()
        if now - fps_timer >= 1.0:
            fps = frame_count / (now - fps_timer)
            frame_count = 0
            fps_timer = now

        # ── Edge overlay ───────────────────────────────────────────────────────
        display = frame_bgr.copy()
        if show_edges:
            gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            blur  = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blur, 40, 120)
            # Tint edges cyan and blend
            tinted = np.zeros_like(frame_bgr)
            tinted[edges > 0] = [255, 255, 0]
            display = cv2.addWeighted(display, 0.8, tinted, 0.5, 0)

        # ── Inference (throttled) ──────────────────────────────────────────────
        if interpreter and (frame_count % infer_every == 0):
            t0 = time.perf_counter()
            results = _run_inference(interpreter, frame_rgb)
            infer_ms = (time.perf_counter() - t0) * 1000
            if results and labels:
                conf, idx = results[0]
                top_conf  = conf
                top_label = labels[idx] if idx < len(labels) else f"class_{idx}"

        # ── HUD ────────────────────────────────────────────────────────────────
        hud_lines = [
            f"FPS: {fps:.1f}",
            f"Infer every {infer_every} frames ({infer_ms:.0f} ms)",
            f"Top: {top_label} ({top_conf*100:.1f}%)",
            "Edges: ON" if show_edges else "Edges: OFF",
        ]
        for i, line in enumerate(hud_lines):
            cv2.putText(display, line, (10, 28 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Confidence bar
        if top_conf > 0:
            bar_w = int(top_conf * 300)
            cv2.rectangle(display, (10, 155), (310, 175), (50, 50, 50), -1)
            cv2.rectangle(display, (10, 155), (10 + bar_w, 175), (0, 200, 0), -1)

        cv2.imshow("RPi Vision Demo — [q] quit", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("e"):
            show_edges = not show_edges
        elif key == ord("+") and infer_every > 1:
            infer_every -= 1
        elif key == ord("-"):
            infer_every += 1

    cam.stop()
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════════════════
# Model download helper
# ══════════════════════════════════════════════════════════════════════════════

def download_model():
    """
    Downloads MobileNetV1 1.0 224 quantised TFLite model + ImageNet labels
    from Google's public storage bucket into ./models/.

    The zip contains:
      mobilenet_v1_1.0_224_quant.tflite   (~4 MB)
      labels_mobilenet_quant_v1_224.txt
    """
    import zipfile, io

    MODEL_DIR.mkdir(exist_ok=True)

    url = "https://storage.googleapis.com/download.tensorflow.org/models/tflite/mobilenet_v1_1.0_224_quant_and_labels.zip"
    print(f"Downloading model from:\n  {url}")

    with urllib.request.urlopen(url) as resp:
        data = resp.read()

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        print("Archive contents:", zf.namelist())
        for name in zf.namelist():
            dest = MODEL_DIR / Path(name).name
            dest.write_bytes(zf.read(name))
            print(f"  Extracted → {dest}")

    # Rename labels file to our expected path if needed
    for candidate in MODEL_DIR.glob("labels*.txt"):
        if candidate != LABELS_PATH:
            candidate.rename(LABELS_PATH)
            print(f"  Renamed labels → {LABELS_PATH}")

    print("\nDone. Run:  python vision_tutorial.py")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RPi 5 Vision Tutorial")
    parser.add_argument("--section", type=int, choices=[1, 2, 3],
                        help="Run only a specific section (1, 2, or 3)")
    parser.add_argument("--download-model", action="store_true",
                        help="Download MobileNetV1 TFLite model and exit")
    args = parser.parse_args()

    if args.download_model:
        download_model()
        sys.exit(0)

    if args.section == 1:
        section1_camera_basics()
    elif args.section == 2:
        section2_opencv_processing()
    elif args.section == 3:
        section3_tflite_still()
    else:
        live_inference_demo()


if __name__ == "__main__":
    main()
