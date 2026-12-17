"""
Helmet Gate - YOLO11 helmet detection + ESP32 gate
EEEB4023 Group Project: AI-Based Motorcycle Helmet Detection for Residential Gate Access

Runs in VS Code on the laptop that has the webcam and the ESP32 (USB cable).
Install once in the VS Code terminal:
    pip install "ultralytics<=8.3.40" pyserial opencv-python

How it works (fully automatic, exit gate):
  1. The camera watches all the time. When a rider's head (Helmet On or Helmet Off) stays in view
     for a few frames, a check starts automatically - no button needed.
  2. For CHECK_SECONDS it counts helmet / no-helmet frames.
  3. Helmet on  -> sends "OPEN": green light, gate opens, closes again after 3 s.
     No helmet  -> sends "DENY": red light for 1 s, gate stays closed.
  4. 2 s after every decision the camera checks again (so a rider who puts the helmet on gets in,
     and a helmet rider still at the gate keeps it open).
  5. Nobody in view -> nothing is sent; the ESP32 stays yellow (waiting).
  (The ESP32 BOOT button still works as a manual trigger, but is not needed.)

Keys in the video window:
  c = start a check from the keyboard (no trigger needed)
  o = force OPEN, d = force DENY   (test the hardware before the model is trained)
  q = quit
"""
import time

import cv2
from ultralytics import YOLO

try:
    import serial
    import serial.tools.list_ports
except ImportError:  # pyserial not installed: run camera-only
    serial = None

# ===================== SETTINGS (edit these) =====================
MODEL_PATH = "best.pt"   # your trained helmet model from Colab
CAMERA_INDEX = 0         # 0 = laptop webcam, 1 = USB webcam
SERIAL_PORT = "COM3"     # Windows: COM3, COM4...  Mac: /dev/cu.usbserial-xxxx  None = no ESP32
BAUD_RATE = 115200

HELMET_CLASS = "Helmet On"       # must match the class names in your Roboflow dataset
NO_HELMET_CLASS = "Helmet Off"

# Inference arguments (same values as the lecturer's notebook)
imgsz = 640
conf_thres = 0.5
iou_thres = 0.45
max_det = 100

# Decision rule: look at the rider for CHECK_SECONDS, not a single frame
CHECK_SECONDS = 2.0
HELMET_CONF = 0.60       # a helmet box only counts above this confidence
NO_HELMET_CONF = 0.50    # a no_helmet box counts above this confidence
HELMET_RATIO_MIN = 0.60  # helmet must appear in at least 60% of frames to open
NO_HELMET_RATIO = 0.20   # no_helmet in 20% or more of frames -> deny (catches a pillion without helmet)

# Automatic trigger
AUTO_TRIGGER = True      # True = the camera starts a check by itself when a rider appears
PRESENCE_FRAMES = 5      # rider must be seen in this many frames in a row before a check starts
OPEN_WAIT = 2.0          # s to wait after OPEN before checking again
DENY_WAIT = 2.0          # s to wait after DENY before checking again
# =================================================================


def open_serial():
    """Connect to the ESP32. Returns None (camera-only mode) if it is not available."""
    if SERIAL_PORT is None or serial is None:
        print("Running WITHOUT ESP32 (camera only).")
        return None
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0)
        time.sleep(2)            # the ESP32 restarts when the port opens
        ser.reset_input_buffer()
        print(f"Connected to ESP32 on {SERIAL_PORT}")
        return ser
    except Exception as err:
        print(f"Could not open {SERIAL_PORT}: {err}")
        print("Available ports:", [p.device for p in serial.tools.list_ports.comports()])
        print("Running WITHOUT ESP32 (camera only).")
        return None


def send(ser, message):
    print(f">> ESP32: {message}")
    if ser:
        ser.write((message + "\n").encode())


def read_lines(ser, buffer):
    """Non-blocking read: returns complete lines from the ESP32 and the leftover buffer."""
    if not ser or ser.in_waiting == 0:
        return [], buffer
    buffer += ser.read(ser.in_waiting).decode(errors="ignore")
    *lines, buffer = buffer.split("\n")
    return [line.strip() for line in lines if line.strip()], buffer


def analyse(result, names):
    """Does this frame contain a confident helmet and/or a confident no_helmet?"""
    helmet = no_helmet = False
    for box in result.boxes:
        name = names[int(box.cls[0])]
        conf = float(box.conf[0])
        if name == HELMET_CLASS and conf >= HELMET_CONF:
            helmet = True
        if name == NO_HELMET_CLASS and conf >= NO_HELMET_CONF:
            no_helmet = True
    return helmet, no_helmet


def decide(frames, helmet_frames, no_helmet_frames):
    """Turn the counts from one check into OPEN / DENY / NORIDER."""
    if frames == 0 or (helmet_frames == 0 and no_helmet_frames == 0):
        return "NORIDER"                       # nobody detected
    if no_helmet_frames / frames >= NO_HELMET_RATIO:
        return "DENY"                          # someone without a helmet
    if helmet_frames / frames >= HELMET_RATIO_MIN:
        return "OPEN"                          # helmet seen consistently
    return "DENY"                              # unsure -> keep the gate closed (safe side)


def rider_present(result, names):
    """Is any helmet / no-helmet head in this frame (above conf_thres)?"""
    return any(names[int(b.cls[0])] in (HELMET_CLASS, NO_HELMET_CLASS) for b in result.boxes)


def main():
    model = YOLO(MODEL_PATH)
    print("Model classes:", model.names)
    if HELMET_CLASS not in model.names.values():
        print(f"WARNING: '{HELMET_CLASS}' is not a class of {MODEL_PATH}. Check HELMET_CLASS / NO_HELMET_CLASS.")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {CAMERA_INDEX}. Try CAMERA_INDEX = 1.")

    ser = open_serial()
    buffer = ""
    checking = False
    check_start = 0.0
    frames = helmet_frames = no_helmet_frames = 0
    status = "Waiting for rider..."
    presence = 0             # consecutive frames with a rider in view
    manual = False           # True when the check was requested by the BOOT button or the 'c' key
    wait_until = 0.0         # no automatic check before this time

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame not received.")
            break

        # Messages from the ESP32 (CHECK = vehicle arrived at the gate)
        lines, buffer = read_lines(ser, buffer)
        for line in lines:
            print(f"<< ESP32: {line}")
            if line == "CHECK" and not checking:
                checking, check_start, manual = True, time.time(), True
                frames = helmet_frames = no_helmet_frames = 0

        # YOLO11 detection on this frame
        result = model.predict(source=frame, conf=conf_thres, iou=iou_thres,
                               max_det=max_det, imgsz=imgsz, verbose=False)[0]
        annotated = result.plot()

        # Automatic trigger: a rider has been in view for PRESENCE_FRAMES frames
        if AUTO_TRIGGER and not checking:
            presence = presence + 1 if rider_present(result, model.names) else 0
            if presence >= PRESENCE_FRAMES and time.time() >= wait_until:
                checking, check_start, manual = True, time.time(), False
                frames = helmet_frames = no_helmet_frames = 0
                presence = 0

        if checking:
            helmet, no_helmet = analyse(result, model.names)
            frames += 1
            helmet_frames += helmet
            no_helmet_frames += no_helmet
            status = f"Checking... helmet {helmet_frames}/{frames}, no helmet {no_helmet_frames}/{frames}"

            if time.time() - check_start >= CHECK_SECONDS:
                decision = decide(frames, helmet_frames, no_helmet_frames)
                print(f"Decision: {decision} (frames {frames}, helmet {helmet_frames}, no_helmet {no_helmet_frames})")
                if decision == "NORIDER":
                    if manual:
                        send(ser, "NORIDER")   # only answer a manual (BOOT button / 'c' key) request
                    status = "Waiting for rider..."
                else:
                    send(ser, decision)
                    status = f"Last decision: {decision}"
                    wait_until = time.time() + (OPEN_WAIT if decision == "OPEN" else DENY_WAIT)
                checking = False

        colour = (0, 200, 255) if checking else (255, 255, 255)
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(annotated, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        cv2.imshow("Helmet Gate (c = check, o = open, d = deny, q = quit)", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c") and not checking:
            checking, check_start, manual = True, time.time(), True
            frames = helmet_frames = no_helmet_frames = 0
        if key == ord("o"):
            send(ser, "OPEN")
            status = "Forced: OPEN"
        if key == ord("d"):
            send(ser, "DENY")
            status = "Forced: DENY"

    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()


if __name__ == "__main__":
    main()
