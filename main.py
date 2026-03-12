from gdx import gdx
import time
import cv2
from ultralytics import YOLO
import sys
from flask import Flask, Response, render_template, jsonify
import threading
from godirect import GoDirect

print("Modules Imported")

# -----------------------------------------------------------------------------
# INITIALISATIONS
# -----------------------------------------------------------------------------

app = Flask(__name__)

# Go Direct
godirect = GoDirect()
print("Searching for Go Direct devices...")
device = godirect.get_device(threshold=-100)
if not device:
    print("No GoDirect device found.")
    sys.exit(0)

print(f"Connecting to {device.name}...")
device.open()
device.enable_sensors([1])  # Index 1 == Illuminance Sensor
device.start(period=500)    # 500ms interval
print("Illuminance Sensor Initialised")

# YOLO model
model = YOLO("yolov8n.pt")

# Initialise cameras
cam0 = cv2.VideoCapture(0)  # Thermal
if not cam0.isOpened():
    print("Error: Could not open video source (Cam0)")
    sys.exit(0)
cam1 = cv2.VideoCapture(1)  # Depth
if not cam1.isOpened():
    print("Error: Could not open video source (Cam1)")
    sys.exit(0)
cam2 = cv2.VideoCapture(2)  # SLAM
if not cam2.isOpened():
    print("Error: Could not open video source (Cam2)")
    sys.exit(0)
print("Cameras initialised")


lock = threading.Lock()
illuminance = 100.0
person_detected = False
html_page = 0  # 0=no person, 1=person, 2=low light

#Reading the illuminance 
def illuminance_loop():
    global illuminance
    while True:
        if device.read():
            new_value = device.sensors[1].value
            with lock:
                illuminance = new_value
            print(f"[ILLUM] Illuminance: {new_value:.2f} lux")
        
#The yolo model
def yolo_loop():
    global person_detected
    person_detected = False

    while True:
        ret, frame = cam0.read()
        if not ret:
            print("[YOLO] Frame capture failed.")
            continue

        # Run YOLO (you can reduce resolution here for speed)
        results = model(frame, stream=True, verbose=False)
        found_person = False
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                if label.lower() == "person":
                    found_person = True

        with lock:
            person_detected = found_person

  

def state_manager():
    global html_page
    while True:
        with lock:
            local_light = illuminance
            local_person = person_detected

        if local_light < 75:
            html_page = 2  # Low light
        elif local_person:
            html_page = 1  # Person detected
        else:
            html_page = 0  # Default


def generate_frames():
    while True:
        with lock:
            current_mode = html_page

        if current_mode == 2:
            cam = cam1
        else:
            cam = cam0

        ret, frame = cam.read()
        if not ret:
            print("Error: Failed to read frame.")
            continue

        if current_mode == 2:
            frame = cv2.putText(frame, "Low Illuminance Detected", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        elif current_mode == 1:
            results = model(frame, stream=True, verbose=False)
            for result in results:
                frame = result.plot()
        else:
            frame = cv2.putText(frame, "No Person Detected", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")


@app.route("/")
def index():
    return render_template("default.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/state")
def state():
    with lock:
        data = {"page": html_page, "person": person_detected, "lux": illuminance}
    return jsonify(data)



if __name__ == "__main__":
    try:
        threading.Thread(target=illuminance_loop, daemon=True).start()
        threading.Thread(target=yolo_loop, daemon=True).start()
        threading.Thread(target=state_manager, daemon=True).start()

        app.run(host="0.0.0.0", port=5000, debug=False)

    finally:
        print("Shutting down...")
        cam0.release()
        cam1.release()
        cam2.release()
        cv2.destroyAllWindows()
        device.stop()
        device.close()
        godirect.quit()