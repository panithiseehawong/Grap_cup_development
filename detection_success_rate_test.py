import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from hp60_sdk_linux import HP60SDKCamera
except Exception:
    try:
        from hp60_sdk import HP60SDKCamera
    except Exception:
        HP60SDKCamera = None


# =========================
# USER SETTINGS
# =========================

PROJECT_DIR = Path(__file__).resolve().parent
HP60_SDK_ROOT = PROJECT_DIR / "EaiCameraSdk_v1.2.28.20241015"

TARGET_GOOD_IMAGES = 100
CAPTURE_ROOT = PROJECT_DIR / "detection_success_rate_frames"

USE_HP60_SDK = True
ALLOW_WEBCAM_FALLBACK = False
CAMERA_ID = 0
HP60_FRAME_WAIT_SECONDS = 8.0

YOLO_MODEL_PATH = str(PROJECT_DIR / "best3.pt")
YOLO_CONF_THRES = 0.40
YOLO_DEVICE = "cpu"
YOLO_IMGSZ = 256
YOLO_TARGET_CLASS = "coffee_cup"

ARUCO_MARKER_ID = 0
ARUCO_DICT = cv2.aruco.DICT_4X4_50

LIVE_WINDOW = "Capture Detection Test Images"
CONFIRM_WINDOW = "Confirm Captured Image"


# =========================
# ARUCO SETUP
# =========================

aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
detector_params = cv2.aruco.DetectorParameters()
detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

aruco_detector = None
if hasattr(cv2.aruco, "ArucoDetector"):
    aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)


def detect_aruco_markers(gray):
    if aruco_detector is not None:
        return aruco_detector.detectMarkers(gray)

    if hasattr(cv2.aruco, "detectMarkers"):
        return cv2.aruco.detectMarkers(
            gray,
            aruco_dict,
            parameters=detector_params
        )

    raise AttributeError("OpenCV aruco marker detection API is not available.")


# =========================
# CAMERA HELPERS
# =========================

hp60_camera = None
hp60_camera_failed = False
webcam_cap = None


def get_rgb_frame():
    global hp60_camera, hp60_camera_failed, webcam_cap

    if USE_HP60_SDK and not hp60_camera_failed:
        if hp60_camera is None and HP60SDKCamera is not None:
            try:
                hp60_camera = HP60SDKCamera(
                    sdk_root=HP60_SDK_ROOT,
                    width=640,
                    height=480,
                    fps=10
                )
                hp60_camera.start()
                print("HP60 SDK source started.")
            except Exception as e:
                hp60_camera_failed = True
                print("HP60 SDK source failed:", e)

        if hp60_camera is not None:
            rgb_frame, _depth_frame = hp60_camera.get_latest_frames()

            if hp60_camera.open_failed:
                hp60_camera_failed = True
                print("HP60 SDK source failed:", hp60_camera.last_error)
                return False, None

            if rgb_frame is None:
                elapsed = time.time() - hp60_camera.last_frame_time
                if elapsed < HP60_FRAME_WAIT_SECONDS:
                    wait_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(
                        wait_frame,
                        "Waiting for HP60 frames...",
                        (40, 240),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2
                    )
                    time.sleep(0.03)
                    return True, wait_frame

                hp60_camera_failed = True
                print("HP60 SDK source produced no frames.")
                return False, None

            return True, rgb_frame

    if not ALLOW_WEBCAM_FALLBACK:
        return False, None

    if webcam_cap is None:
        webcam_cap = cv2.VideoCapture(CAMERA_ID)
        if not webcam_cap.isOpened():
            return False, None

    ok, frame = webcam_cap.read()
    return ok, frame


def release_camera():
    if webcam_cap is not None:
        webcam_cap.release()
    if hp60_camera is not None:
        hp60_camera.stop()


# =========================
# DETECTION HELPERS
# =========================

def get_best_cup_detection(results, model_names, conf_thres):
    best_box = None
    best_conf = -1.0

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            class_name = model_names[cls_id]

            if class_name != YOLO_TARGET_CLASS:
                continue
            if conf < conf_thres:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            if conf > best_conf:
                best_conf = conf
                best_box = (x1, y1, x2, y2, conf)

    return best_box


def detect_target_aruco(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    marker_corners, marker_ids, _ = detect_aruco_markers(gray)

    if marker_ids is None or len(marker_ids) == 0:
        return False, marker_corners, marker_ids

    marker_ids_flat = marker_ids.reshape(-1)
    found = bool(np.any(marker_ids_flat == ARUCO_MARKER_ID))
    return found, marker_corners, marker_ids


def analyze_image(image_path, model):
    frame = cv2.imread(str(image_path))
    if frame is None:
        return None

    aruco_found, marker_corners, marker_ids = detect_target_aruco(frame)

    results = model(
        frame,
        verbose=False,
        device=YOLO_DEVICE,
        imgsz=YOLO_IMGSZ
    )
    best_cup = get_best_cup_detection(results, model.names, YOLO_CONF_THRES)
    cup_found = best_cup is not None

    return {
        "filename": image_path.name,
        "cup_found": cup_found,
        "aruco_found": aruco_found,
        "both_found": cup_found and aruco_found,
        "cup_conf": 0.0 if best_cup is None else float(best_cup[4]),
        "marker_ids": [] if marker_ids is None else marker_ids.reshape(-1).astype(int).tolist(),
        "frame": frame,
        "best_cup": best_cup,
        "marker_corners": marker_corners,
        "marker_ids_raw": marker_ids,
    }


def draw_analysis_overlay(result):
    frame = result["frame"].copy()

    if result["best_cup"] is not None:
        x1, y1, x2, y2, conf = result["best_cup"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            frame,
            f"cup {conf:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

    if result["marker_ids_raw"] is not None:
        cv2.aruco.drawDetectedMarkers(
            frame,
            result["marker_corners"],
            result["marker_ids_raw"]
        )

    status = (
        f"cup={int(result['cup_found'])} "
        f"aruco={int(result['aruco_found'])} "
        f"both={int(result['both_found'])}"
    )
    cv2.putText(
        frame,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if result["both_found"] else (0, 0, 255),
        2
    )

    return frame


# =========================
# CAPTURE FLOW
# =========================

def make_run_folder():
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = CAPTURE_ROOT / run_name
    image_dir = run_dir / "images"
    annotated_dir = run_dir / "annotated"
    image_dir.mkdir(parents=True, exist_ok=False)
    annotated_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, image_dir, annotated_dir


def capture_images(image_dir):
    accepted_count = 0
    cv2.namedWindow(LIVE_WINDOW, cv2.WINDOW_NORMAL)
    cv2.namedWindow(CONFIRM_WINDOW, cv2.WINDOW_NORMAL)

    print("Capture controls:")
    print("  c = capture current frame")
    print("  v = accept captured frame")
    print("  r / Esc = reject captured frame")
    print("  q = quit early")

    try:
        while accepted_count < TARGET_GOOD_IMAGES:
            ok, frame = get_rgb_frame()
            if not ok or frame is None:
                print("Failed to read frame.")
                break

            live_view = frame.copy()
            cv2.putText(
                live_view,
                f"Accepted {accepted_count}/{TARGET_GOOD_IMAGES} | c=capture q=quit",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )
            cv2.imshow(LIVE_WINDOW, live_view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if key != ord("c"):
                continue

            captured = frame.copy()
            while True:
                confirm_view = captured.copy()
                cv2.putText(
                    confirm_view,
                    "Press v=accept, r/Esc=reject, q=quit",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2
                )
                cv2.imshow(CONFIRM_WINDOW, confirm_view)
                confirm_key = cv2.waitKey(0) & 0xFF

                if confirm_key == ord("v"):
                    next_count = accepted_count + 1
                    image_path = image_dir / f"capture_{next_count:03d}.png"
                    saved = cv2.imwrite(str(image_path), captured)
                    if not saved or not image_path.exists():
                        print(f"Save failed, not counted: {image_path.name}")
                        break

                    accepted_count = next_count
                    print(f"Accepted {accepted_count}/{TARGET_GOOD_IMAGES}: {image_path.name}")
                    break

                if confirm_key in (ord("r"), 27):
                    print("Rejected captured frame.")
                    break

                if confirm_key == ord("q"):
                    return accepted_count

    finally:
        release_camera()
        cv2.destroyAllWindows()

    return accepted_count


# =========================
# ANALYSIS FLOW
# =========================

def analyze_captures(image_dir, annotated_dir, run_dir):
    # Give Windows/OneDrive-backed folders a moment to make new files visible.
    expected_count = TARGET_GOOD_IMAGES
    for _ in range(20):
        image_paths = sorted(image_dir.glob("*.png"))
        if len(image_paths) >= expected_count:
            break
        time.sleep(0.1)

    image_paths = sorted(image_dir.glob("*.png"))
    if not image_paths:
        print("No accepted images to analyze.")
        return

    existing_names = {path.name for path in image_paths}
    missing_names = [
        f"capture_{idx:03d}.png"
        for idx in range(1, TARGET_GOOD_IMAGES + 1)
        if f"capture_{idx:03d}.png" not in existing_names
    ]
    if missing_names:
        print("Missing accepted image files:", ", ".join(missing_names))

    print("Loading YOLO model:", YOLO_MODEL_PATH)
    model = YOLO(YOLO_MODEL_PATH)
    try:
        model.fuse()
    except Exception:
        pass

    rows = []
    cup_count = 0
    aruco_count = 0
    both_count = 0

    for idx, image_path in enumerate(image_paths, start=1):
        result = analyze_image(image_path, model)
        if result is None:
            print(f"{idx}/{len(image_paths)} {image_path.name}: could not read image")
            continue

        cup_count += int(result["cup_found"])
        aruco_count += int(result["aruco_found"])
        both_count += int(result["both_found"])

        rows.append(result)
        annotated = draw_analysis_overlay(result)
        cv2.imwrite(str(annotated_dir / image_path.name), annotated)

        print(
            f"{idx}/{len(image_paths)} {image_path.name}: "
            f"cup={int(result['cup_found'])}, "
            f"aruco={int(result['aruco_found'])}, "
            f"both={int(result['both_found'])}, "
            f"conf={result['cup_conf']:.2f}, "
            f"ids={result['marker_ids']}"
        )

    total = len(rows)
    if total == 0:
        print("No valid images were analyzed.")
        return

    cup_percent = 100.0 * cup_count / total
    aruco_percent = 100.0 * aruco_count / total
    both_percent = 100.0 * both_count / total

    csv_path = run_dir / "detection_success_rate_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename",
            "cup_found",
            "aruco_found",
            "both_found",
            "cup_conf",
            "marker_ids",
        ])
        for row in rows:
            writer.writerow([
                row["filename"],
                int(row["cup_found"]),
                int(row["aruco_found"]),
                int(row["both_found"]),
                f"{row['cup_conf']:.4f}",
                row["marker_ids"],
            ])

    print()
    print("Detection Success Rate Summary")
    print(f"Total accepted images: {total}")
    print(f"Cup detected:        {cup_count}/{total} = {cup_percent:.2f}%")
    print(f"ArUco detected:      {aruco_count}/{total} = {aruco_percent:.2f}%")
    print(f"Both detected:       {both_count}/{total} = {both_percent:.2f}%")
    print("Saved CSV:", csv_path)
    print("Saved annotated images:", annotated_dir)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--analyze":
        run_dir = Path(sys.argv[2])
        image_dir = run_dir / "images"
        annotated_dir = run_dir / "annotated"
        annotated_dir.mkdir(parents=True, exist_ok=True)
        analyze_captures(image_dir, annotated_dir, run_dir)
        return

    run_dir, image_dir, annotated_dir = make_run_folder()
    print("Run folder:", run_dir)

    accepted_count = capture_images(image_dir)
    print(f"Accepted images: {accepted_count}/{TARGET_GOOD_IMAGES}")

    if accepted_count < TARGET_GOOD_IMAGES:
        print("Capture ended before reaching target. Analyzing accepted images only.")

    analyze_captures(image_dir, annotated_dir, run_dir)


if __name__ == "__main__":
    main()
