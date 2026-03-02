import cv2
import mediapipe as mp
import time
import numpy as np
import urllib.request
from collections import deque
from pathlib import Path
from selenium import webdriver
import threading

browser_open = False
driver = None

def launch_browser():
    global driver, browser_open
    try:
        driver = webdriver.Chrome()
        driver.get("https://careers.mcdonalds.com.sg/")
        browser_open = True
    except Exception as e:
        print(f"Error: {e}")
        browser_open = False

file_path = Path("face_landmarker_v2_with_blendshapes.task")
url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
output_path = "face_landmarker_v2_with_blendshapes.task"

if file_path.is_file():
    print(f"The file {file_path} already exists.")
else:
    print(f"The file {file_path} does not exist.")
    print(f"Downloading model from {url}...")
    urllib.request.urlretrieve(url, output_path)
    print(f"Model downloaded to: {output_path}")

# Configuration
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='face_landmarker_v2_with_blendshapes.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

# Initialize video capture
cap = cv2.VideoCapture(0)

blink_timer = 0
distraction_count = 0
offset_history = deque(maxlen=5)

def get_ear(top, bottom, left, right):
    v = np.sqrt((top.x - bottom.x)**2 + (top.y - bottom.y)**2)
    h = np.sqrt((left.x - right.x)**2 + (left.y - right.y)**2)
    return v / h

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success: 
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        is_distracted = False
        offset_x = 0
        offset_y = 0
        smooth_offset_x = 0
        smooth_offset_y = 0
        eyes_closed = False

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:
            
            overlay = frame.copy()
            
            for face_landmarks in result.face_landmarks:
                for lm in face_landmarks:
                    x, y = int(lm.x * w), int(lm.y * h)
                    cv2.circle(overlay, (x, y), 1, (0, 255, 0), -1)
                alpha = 1.0
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)
                
                nose = face_landmarks[1]
                left_eye = face_landmarks[33]
                right_eye = face_landmarks[263]
                left_mouth = face_landmarks[61]
                right_mouth = face_landmarks[291]
                
                forehead = face_landmarks[10]
                chin = face_landmarks[152]
                
                face_width = np.sqrt((face_landmarks[454].x - face_landmarks[234].x)**2 + (face_landmarks[454].y - face_landmarks[234].y)**2)
                face_height = np.sqrt((face_landmarks[10].x - face_landmarks[152].x)**2 + (face_landmarks[10].y - face_landmarks[152].y)**2)

                nose_pos = (int(nose.x * w), int(nose.y * h))
                left_eye_pos = (int(left_eye.x * w), int(left_eye.y * h))
                right_eye_pos = (int(right_eye.x * w), int(right_eye.y * h))
                
                cv2.circle(frame, nose_pos, 8, (255, 0, 0), -1)
                cv2.circle(frame, left_eye_pos, 6, (0, 255, 255), -1)
                cv2.circle(frame, right_eye_pos, 6, (0, 255, 255), -1)

                center_eyes_x = (left_eye.x + right_eye.x) / 2
                offset_x = (nose.x - center_eyes_x) / face_width
                
                center_eyes_y = (left_eye.y + right_eye.y) / 2
                offset_y = (nose.y - center_eyes_y) / face_height
                
                left_eye_top = face_landmarks[159]
                left_eye_bottom = face_landmarks[145]
                eye_distance = np.sqrt((left_eye_top.x - left_eye_bottom.x)**2 + 
                                       (left_eye_top.y - left_eye_bottom.y)**2)
                
                ear_left = get_ear(face_landmarks[159], face_landmarks[145], face_landmarks[33], face_landmarks[133])
                ear_right = get_ear(face_landmarks[386], face_landmarks[374], face_landmarks[263], face_landmarks[362])
                avg_ear = (ear_left + ear_right) / 2
                
                eyes_closed = avg_ear < 0.2
                
                offset_history.append((offset_x, offset_y))
                smooth_offset_x = np.mean([o[0] for o in offset_history])
                smooth_offset_y = np.mean([o[1] for o in offset_history])
                
                print(f"offset_x: {smooth_offset_x:.4f}, offset_y: {smooth_offset_y:.4f}, eye_dist: {eye_distance:.4f}, closed: {eyes_closed}")

                if (abs(smooth_offset_x) > 0.10 or abs(smooth_offset_y - 0.2) > 0.2) or eyes_closed:
                    distraction_count += 1
                else:
                    distraction_count = max(0, distraction_count - 1)
                
                if distraction_count > 5:
                    is_distracted = True
                    
        if is_distracted:
            blink_timer += 1
            
            if (blink_timer // 5) % 2 == 0: 
                cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 20)
                cv2.putText(frame, "STAY FOCUS !", (w//4, h//2), 
                            cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)
                
            if not browser_open:
                browser_open = True # On le passe à True tout de suite pour ne pas relancer 50 threads
                threading.Thread(target=launch_browser, daemon=True).start()
        
        else:
            blink_timer = 0
            cv2.putText(frame, "Attention OK", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if browser_open:
                if driver:
                    driver.quit()
                    driver = None
                browser_open = False
                
        cv2.putText(frame, f"offset_x: {smooth_offset_x:.4f}", (20, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"offset_y: {smooth_offset_y:.4f}", (20, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Eyes: {'CLOSED' if eyes_closed else 'OPEN'}", (20, 130), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('Eye Tracking Alert', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
