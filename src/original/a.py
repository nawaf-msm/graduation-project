import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
import face_recognition
import os

# Load Dlib's face detector
detector = dlib.get_frontal_face_detector()

# Load Dlib's pre-trained facial landmark predictor model
predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

# Initialize camera
cap = cv2.VideoCapture(0)  # 0 for default camera

# Variables to store initial face direction
initial_yaw = None
initial_pitch = None
initial_roll = None
direction_threshold = 15  # Threshold for face direction change
pitch_threshold = 11  # Specific threshold for pitch

# Variables for motion detection
motion_threshold = 0.9  # Lowered threshold for motion detection sensitivity
motion_buffer = []

# Function to check if mouth is open
def mouth_open(landmarks):
    mouth_points = [landmarks.part(n) for n in range(48, 68)]
    top_lip = dist.euclidean((mouth_points[3].x, mouth_points[3].y), (mouth_points[9].x, mouth_points[9].y))
    bottom_lip = dist.euclidean((mouth_points[2].x, mouth_points[2].y), (mouth_points[10].x, mouth_points[10].y))
    lip_distance = (top_lip + bottom_lip) / 2
    return lip_distance > 30  # threshold for lips

# Function to get face direction (yaw, pitch, roll)
def get_face_direction(landmarks, frame):
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye left corner
        (225.0, 170.0, -135.0),      # Right eye right corner
        (-150.0, -150.0, -125.0),    # Left Mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ])

    image_points = np.array([
        (landmarks.part(30).x, landmarks.part(30).y),     # Nose tip
        (landmarks.part(8).x, landmarks.part(8).y),       # Chin
        (landmarks.part(36).x, landmarks.part(36).y),     # Left eye left corner
        (landmarks.part(45).x, landmarks.part(45).y),     # Right eye right corner
        (landmarks.part(48).x, landmarks.part(48).y),     # Left Mouth corner
        (landmarks.part(54).x, landmarks.part(54).y)      # Right mouth corner
    ], dtype="double")

    size = frame.shape
    focal_length = size[1]
    center = (size[1] // 2, size[0] // 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    
    rvec_matrix = cv2.Rodrigues(rotation_vector)[0]
    proj_matrix = np.hstack((rvec_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
    
    yaw, pitch, roll = [np.squeeze(np.asarray(angle)) for angle in euler_angles]

    return yaw, pitch, roll

# Function for texture analysis
def analyze_texture(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var

# Load known face names from text file
def load_known_face_names(file_path):
    with open(file_path, 'r') as file:
        names = file.read().splitlines()
    return names

# Load reference images from a folder
def load_reference_images(folder_path):
    images = []
    for file_name in os.listdir(folder_path):
        if file_name.endswith(('.jpg', '.jpeg', '.png')):
            images.append(os.path.join(folder_path, file_name))
    return images

# Load known face names and reference images
known_face_names = load_known_face_names("models/Student_Names.txt")
reference_images_folder = "images"
images = load_reference_images(reference_images_folder)

# List of reference images
known_face_encodings = []

# Load and encode the reference images
for image_path in images:
    image = face_recognition.load_image_file(image_path)
    face_encodings = face_recognition.face_encodings(image)
    if face_encodings:
        known_face_encodings.append(face_encodings[0])

# Main loop
prev_frame = None
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    if len(faces) == 0:
        cv2.putText(frame, "Warning: No Face Detected!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        for face in faces:
            landmarks = predictor(gray, face)

            # Draw facial landmarks on the frame
            for n in range(0, 68):
                x = landmarks.part(n).x
                y = landmarks.part(n).y
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Check if mouth is open
            if mouth_open(landmarks):
                cv2.putText(frame, "Warning: Mouth Open!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Get face direction
            yaw, pitch, roll = get_face_direction(landmarks, frame)

            if initial_yaw is None and initial_pitch is None and initial_roll is None:
                initial_yaw, initial_pitch, initial_roll = yaw, pitch, roll

            # Check if face direction has changed significantly
            if (abs(yaw - initial_yaw) > direction_threshold or
                abs(pitch - initial_pitch) > pitch_threshold or
                abs(roll - initial_roll) > direction_threshold):
                cv2.putText(frame, "Warning: Face Direction Changed!", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Face recognition
            rgb_frame = frame[:, :, ::-1]  # Convert BGR to RGB
            face_encodings = face_recognition.face_encodings(rgb_frame)

            for face_encoding in face_encodings:
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                name = "Unknown Student"
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]
                cv2.putText(frame, f"Verified Student: {name}", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Motion detection
            if prev_frame is not None:
                frame_delta = cv2.absdiff(prev_frame, gray)
                thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
                motion_score = np.sum(thresh) / (frame.shape[0] * frame.shape[1])
                motion_buffer.append(motion_score > motion_threshold)

                # Keep a buffer of the last 90 frames
                if len(motion_buffer) > 90:
                    motion_buffer.pop(0)

                motion_detected = any(motion_buffer)

                if not motion_detected:
                    cv2.putText(frame, "Warning: No Motion Detected!", (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Texture analysis
            texture_score = analyze_texture(frame)
            if texture_score < 10:  # Threshold for smooth textures (like statues)
                cv2.putText(frame, "Warning: Texture Indicates Statue!", (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            prev_frame = gray

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

