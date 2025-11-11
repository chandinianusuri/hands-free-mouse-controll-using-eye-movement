import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Initialize mediapipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
screen_w, screen_h = pyautogui.size()

# Start video capture
cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    # Flip frame horizontally for mirror view
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process with MediaPipe
    result = face_mesh.process(rgb_frame)
    landmarks_points = result.multi_face_landmarks

    if landmarks_points:
        # Get landmarks for first detected face
        landmarks = landmarks_points[0].landmark

        # Get eye coordinates
        left_eye = [landmarks[145], landmarks[159]]  # upper & lower eyelid
        right_eye = [landmarks[374], landmarks[386]] # upper & lower eyelid

        # Get pupil position (landmark 474–478 are iris of right eye)
        right_iris = landmarks[473]
        x = int(right_iris.x * frame.shape[1])
        y = int(right_iris.y * frame.shape[0])

        # Map to screen coordinates
        screen_x = np.interp(x, [0, frame.shape[1]], [0, screen_w])
        screen_y = np.interp(y, [0, frame.shape[0]], [0, screen_h])
        pyautogui.moveTo(screen_x, screen_y)

        # Detect blink (distance between eyelids)
        left_eye_distance = abs(left_eye[0].y - left_eye[1].y)
        right_eye_distance = abs(right_eye[0].y - right_eye[1].y)

        blink_threshold = 0.015
        if left_eye_distance < blink_threshold and right_eye_distance < blink_threshold:
            pyautogui.click()
            pyautogui.sleep(1)

        # Visual markers
        for landmark in [right_iris]:
            cx, cy = int(landmark.x * frame.shape[1]), int(landmark.y * frame.shape[0])
            cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)

    cv2.imshow('Hands-Free Mouse Control', frame)
    if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to exit
        break

cam.release()
cv2.destroyAllWindows()
