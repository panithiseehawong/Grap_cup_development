import time
from pathlib import Path

import cv2
import numpy as np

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

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 10
HP60_FRAME_WAIT_SECONDS = 8.0

# These must match the printed ChArUco board used for calibration.
SQUARES_X = 6
SQUARES_Y = 8
SQUARE_LENGTH = 0.032
MARKER_LENGTH = 0.0235
ARUCO_DICT = cv2.aruco.DICT_4X4_50

MIN_CORNERS_PER_FRAME = 12
MIN_CALIBRATION_FRAMES = 15

OUTPUT_FILE = PROJECT_DIR / "charo_deck" / "aruco_1.npz"
SAVED_FRAMES_DIR = PROJECT_DIR / "charo_deck" / "aruco_1_frames"

WINDOW_NAME = "HP60 ChArUco Calibration"


# =========================
# SETUP
# =========================

aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
charuco_board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH,
    MARKER_LENGTH,
    aruco_dict
)

detector_params = cv2.aruco.DetectorParameters()
detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
detector_params.adaptiveThreshWinSizeMin = 3
detector_params.adaptiveThreshWinSizeMax = 53
detector_params.adaptiveThreshWinSizeStep = 4

charuco_params = cv2.aruco.CharucoParameters()
charuco_params.tryRefineMarkers = True
refine_params = cv2.aruco.RefineParameters()
charuco_detector = cv2.aruco.CharucoDetector(
    charuco_board,
    charuco_params,
    detector_params,
    refine_params
)


def get_hp60_frame(camera):
    rgb, _depth = camera.get_latest_frames()
    if rgb is None:
        return None
    return rgb


def detect_charuco_points(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    charuco_corners, charuco_ids, marker_corners, marker_ids = charuco_detector.detectBoard(gray)

    if charuco_ids is None or charuco_corners is None:
        return None, None, None, None, marker_corners, marker_ids

    if len(charuco_ids) < MIN_CORNERS_PER_FRAME:
        return None, None, charuco_corners, charuco_ids, marker_corners, marker_ids

    obj_points, img_points = charuco_board.matchImagePoints(charuco_corners, charuco_ids)
    if obj_points is None or img_points is None:
        return None, None, charuco_corners, charuco_ids, marker_corners, marker_ids

    obj_points = obj_points.reshape(-1, 3).astype(np.float32)
    img_points = img_points.reshape(-1, 2).astype(np.float32)

    if len(obj_points) < MIN_CORNERS_PER_FRAME:
        return None, None, charuco_corners, charuco_ids, marker_corners, marker_ids

    return obj_points, img_points, charuco_corners, charuco_ids, marker_corners, marker_ids


def draw_status(display, valid_corners, saved_count, message):
    color = (0, 255, 0) if valid_corners else (0, 0, 255)
    status = "board OK" if valid_corners else "board NOT ready"
    lines = [
        f"{status}",
        f"saved frames: {saved_count}",
        "space/s: save frame | c: calibrate | r: reset | q: quit",
        message,
    ]

    for i, line in enumerate(lines):
        if not line:
            continue
        cv2.putText(
            display,
            line,
            (20, 35 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color if i == 0 else (255, 255, 255),
            2
        )


def save_sample_frame(frame, sample_index):
    SAVED_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    path = SAVED_FRAMES_DIR / f"frame_{sample_index:03d}.png"
    cv2.imwrite(str(path), frame)
    return path


def calibrate_camera(all_obj_points, all_img_points, image_size):
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        all_obj_points,
        all_img_points,
        image_size,
        None,
        None
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_FILE,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        reprojection_error=float(ret),
        image_width=int(image_size[0]),
        image_height=int(image_size[1]),
        squares_x=int(SQUARES_X),
        squares_y=int(SQUARES_Y),
        square_length=float(SQUARE_LENGTH),
        marker_length=float(MARKER_LENGTH),
        saved_frames=int(len(all_obj_points))
    )

    return ret, camera_matrix, dist_coeffs, rvecs, tvecs


def main():
    if HP60SDKCamera is None:
        print("HP60 SDK wrapper could not be imported.")
        return

    camera = HP60SDKCamera(
        sdk_root=HP60_SDK_ROOT,
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        fps=CAMERA_FPS
    )

    all_obj_points = []
    all_img_points = []
    message = "Move the ChArUco board around the HP60 RGB view."

    try:
        camera.start()
        print("HP60 SDK source started.")
        print("Controls: space/s save, c calibrate, r reset, q quit.")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        start_time = time.time()

        while True:
            frame = get_hp60_frame(camera)

            if camera.open_failed:
                print("HP60 SDK source failed:", camera.last_error)
                break

            if frame is None:
                if time.time() - start_time < HP60_FRAME_WAIT_SECONDS:
                    display = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
                    draw_status(
                        display,
                        False,
                        len(all_obj_points),
                        "Waiting for HP60 RGB frames..."
                    )
                    cv2.imshow(WINDOW_NAME, display)
                    if cv2.waitKey(30) & 0xFF == ord("q"):
                        break
                    continue

                print("HP60 SDK source produced no RGB frames.")
                break

            display = frame.copy()
            (
                obj_points,
                img_points,
                charuco_corners,
                charuco_ids,
                marker_corners,
                marker_ids
            ) = detect_charuco_points(frame)

            if marker_ids is not None and marker_corners is not None:
                cv2.aruco.drawDetectedMarkers(display, marker_corners, marker_ids)

            valid = obj_points is not None and img_points is not None
            if charuco_corners is not None and charuco_ids is not None:
                cv2.aruco.drawDetectedCornersCharuco(display, charuco_corners, charuco_ids)

            draw_status(display, valid, len(all_obj_points), message)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if key in (ord("s"), ord(" ")):
                if not valid:
                    message = f"Need at least {MIN_CORNERS_PER_FRAME} good ChArUco corners."
                    print(message)
                    continue

                all_obj_points.append(obj_points)
                all_img_points.append(img_points)
                saved_path = save_sample_frame(frame, len(all_obj_points))
                message = f"Saved frame {len(all_obj_points)}: {saved_path.name}"
                print(message)

            if key == ord("r"):
                all_obj_points.clear()
                all_img_points.clear()
                message = "Reset saved calibration samples."
                print(message)

            if key == ord("c"):
                if len(all_obj_points) < MIN_CALIBRATION_FRAMES:
                    message = (
                        f"Need at least {MIN_CALIBRATION_FRAMES} saved frames "
                        f"before calibration."
                    )
                    print(message)
                    continue

                image_size = (frame.shape[1], frame.shape[0])
                ret, camera_matrix, dist_coeffs, _rvecs, _tvecs = calibrate_camera(
                    all_obj_points,
                    all_img_points,
                    image_size
                )

                message = f"Saved {OUTPUT_FILE.name}, reprojection error={ret:.4f}"
                print(message)
                print("camera_matrix =")
                print(camera_matrix)
                print("dist_coeffs =")
                print(dist_coeffs)

    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
