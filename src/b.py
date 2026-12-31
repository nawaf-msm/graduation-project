import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist

# Load Dlib's face detector
detector = dlib.get_frontal_face_detector()

# Load Dlib's pre-trained facial landmark predictor model
predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

# Load YOLOv4
net = cv2.dnn.readNet("models/yolov4.weights", "models/yolov4.cfg")

# Set backend and target to CUDA
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

classes = []
with open("models/Objects.txt", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# Adjusting for YOLOv4
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Initialize camera
cap = cv2.VideoCapture(0)  # 0 for default camera

# Variables to store initial face direction
initial_yaw = None
initial_pitch = None
initial_roll = None
direction_threshold = 15  
pitch_threshold = 11  #  threshold pitch

def mouth_open(landmarks):
    # Mouth landmark points
    mouth_points = [landmarks.part(n) for n in range(48, 68)]
    
    # Calculate the vertical distance between the top and bottom lip
    top_lip = dist.euclidean((mouth_points[3].x, mouth_points[3].y), (mouth_points[9].x, mouth_points[9].y))
    bottom_lip = dist.euclidean((mouth_points[2].x, mouth_points[2].y), (mouth_points[10].x, mouth_points[10].y))
    
    # Average the distances for stability
    lip_distance = (top_lip + bottom_lip) / 2

    return lip_distance > 30  # lip distance

def get_face_direction(landmarks):
    # 3D model points of the facial landmarks
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye left corner
        (225.0, 170.0, -135.0),      # Right eye right corner
        (-150.0, -150.0, -125.0),    # Left Mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ])

    # 2D image points of the facial landmarks
    image_points = np.array([
        (landmarks.part(30).x, landmarks.part(30).y),     # Nose tip
        (landmarks.part(8).x, landmarks.part(8).y),       # Chin
        (landmarks.part(36).x, landmarks.part(36).y),     # Left eye left corner
        (landmarks.part(45).x, landmarks.part(45).y),     # Right eye right corner
        (landmarks.part(48).x, landmarks.part(48).y),     # Left Mouth corner
        (landmarks.part(54).x, landmarks.part(54).y)      # Right mouth corner
    ], dtype="double")

    # Camera matrix
    size = frame.shape
    focal_length = size[1]
    center = (size[1] // 2, size[0] // 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    # Assuming no lens distortion
    dist_coeffs = np.zeros((4, 1))

    # Solve for the head pose
    success, rotation_vector, translation_vector = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    
    # Extract yaw, pitch, and roll from the rotation matrix
    rvec_matrix = cv2.Rodrigues(rotation_vector)[0]
    proj_matrix = np.hstack((rvec_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
    
    yaw, pitch, roll = [np.squeeze(np.asarray(angle)) for angle in euler_angles]

    return yaw, pitch, roll

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    height, width, channels = frame.shape

    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale frame
    faces = detector(gray)

    # Detect objects using YOLO
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    # Initialize variables to keep track of detections
    boxes = []
    confidences = []
    class_ids = []
    
    # Loop through all detections
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                # Object detected with confidence greater than 0.5
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                # Store detected object details
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Apply non-maxima suppression to suppress weak, overlapping bounding boxes
    indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=0.5, nms_threshold=0.4)

    # Reset counts and warnings
    person_count = 0
    phone_count = 0
    show_person_warning = False
    show_phone_warning = False

    # Check if indices is not empty and count persons and phones
    if len(indices) > 0:
        for i in indices.flatten():
            class_id = class_ids[i]
            if classes[class_id] == 'person':
                person_count += 1
            elif classes[class_id] == 'cell phone':
                phone_count += 1

    # Determine warnings based on counts
    if person_count > 1:
        show_person_warning = True
    if phone_count >= 1:
        show_phone_warning = True

    # Draw bounding boxes and labels
    if len(indices) > 0:
        for i in indices.flatten():
            box = boxes[i]
            x, y, w, h = box
            class_id = class_ids[i]
            label = f"{classes[class_id]}: {confidences[i]:.2f}"

            # Draw bounding box and label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    if len(faces) == 0:
        cv2.putText(frame, "Warning: No Face Detected!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        # Loop over each detected face
        for face in faces:
            # Get the landmarks/parts for the face in box d.
            landmarks = predictor(gray, face)

            # Loop over all 68 facial landmarks and draw them on the frame
            for n in range(0, 68):
                x = landmarks.part(n).x
                y = landmarks.part(n).y
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Check if mouth is open
            if mouth_open(landmarks):
                cv2.putText(frame, "Warning: Mouth Open!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Get face direction
            yaw, pitch, roll = get_face_direction(landmarks)

            # Initialize the initial face direction
            if initial_yaw is None and initial_pitch is None and initial_roll is None:
                initial_yaw, initial_pitch, initial_roll = yaw, pitch, roll

            # Check if face direction has changed significantly
            if (abs(yaw - initial_yaw) > direction_threshold or
                abs(pitch - initial_pitch) > pitch_threshold or
                abs(roll - initial_roll) > direction_threshold):
                cv2.putText(frame, "Warning: Face Direction Changed!", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show warnings if conditions met
    if show_person_warning:
        cv2.putText(frame, "Warning: More than one person detected!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    if show_phone_warning:
        cv2.putText(frame, "Warning: Phone detected!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show the frame
    cv2.imshow("Camera", frame)
    key = cv2.waitKey(1) & 0xFF

    # Exit on 'q' key
    if key == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
