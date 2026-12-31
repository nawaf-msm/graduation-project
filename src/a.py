"""Identity, landmark, motion, and texture monitoring (original program A).

Algorithms and default thresholds are preserved from the graduation project.
Reliability changes are limited to repository-relative paths, sorted and
paired reference data, clear missing-file errors, configurable thresholds,
and guaranteed camera cleanup.
"""
from __future__ import annotations
from pathlib import Path
from common import Thresholds, direction_changed, mouth_is_open, pair_names_with_encodings, project_path, require_files, sorted_reference_images

def mouth_open(landmarks, threshold=30.0):
    points=[(landmarks.part(n).x, landmarks.part(n).y) for n in range(48,68)]
    return mouth_is_open(points, threshold)

def get_face_direction(cv2, np, landmarks, frame):
    model_points=np.array([(0.0,0.0,0.0),(0.0,-330.0,-65.0),(-225.0,170.0,-135.0),(225.0,170.0,-135.0),(-150.0,-150.0,-125.0),(150.0,-150.0,-125.0)])
    image_points=np.array([(landmarks.part(i).x,landmarks.part(i).y) for i in (30,8,36,45,48,54)],dtype="double")
    size=frame.shape; focal=size[1]; center=(size[1]//2,size[0]//2)
    camera=np.array([[focal,0,center[0]],[0,focal,center[1]],[0,0,1]],dtype="double")
    success,rotation,translation=cv2.solvePnP(model_points,image_points,camera,np.zeros((4,1)))
    if not success: raise RuntimeError("Head-pose solvePnP failed")
    proj=np.hstack((cv2.Rodrigues(rotation)[0],translation))
    angles=cv2.decomposeProjectionMatrix(proj)[6]
    return tuple(float(np.squeeze(np.asarray(a))) for a in angles)

def analyze_texture(cv2, frame):
    return cv2.Laplacian(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()

def load_known_faces(face_recognition, names_path: Path, images_folder: Path):
    names=[x.strip() for x in names_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    paths=sorted_reference_images(images_folder); encodings=[]
    for path in paths:
        found=face_recognition.face_encodings(face_recognition.load_image_file(str(path)))
        encodings.append(found[0] if found else None)
    return pair_names_with_encodings(names,paths,encodings)

def main():
    import cv2, dlib, face_recognition, numpy as np
    t=Thresholds.from_env()
    predictor_path=project_path("models","shape_predictor_68_face_landmarks.dat")
    names_path=project_path("models","Student_Names.txt"); images=project_path("images")
    require_files([predictor_path,names_path])
    names,encodings=load_known_faces(face_recognition,names_path,images)
    if not encodings: raise RuntimeError("No usable reference face encodings found")
    detector=dlib.get_frontal_face_detector(); predictor=dlib.shape_predictor(str(predictor_path))
    cap=cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Could not open default camera (index 0)")
    initial=None; buffer=[]; prev=None
    try:
        while True:
            ret,frame=cap.read()
            if not ret: break
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); faces=detector(gray)
            if len(faces)==0:
                cv2.putText(frame,"Warning: No Face Detected!",(50,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            for face in faces:
                lm=predictor(gray,face)
                for n in range(68): cv2.circle(frame,(lm.part(n).x,lm.part(n).y),2,(0,255,0),-1)
                if mouth_open(lm,t.mouth_lip_distance_px): cv2.putText(frame,"Warning: Mouth Open!",(50,100),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                direction=get_face_direction(cv2,np,lm,frame)
                if initial is None: initial=direction
                elif direction_changed(initial,direction,t): cv2.putText(frame,"Warning: Face Direction Changed!",(50,150),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                for enc in face_recognition.face_encodings(frame[:,:,::-1]):
                    matches=face_recognition.compare_faces(encodings,enc)
                    best=int(np.argmin(face_recognition.face_distance(encodings,enc)))
                    label=f"Verified Student: {names[best]}" if matches[best] else "Unknown Student"
                    cv2.putText(frame,label,(50,200),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
                if prev is not None:
                    thresh=cv2.threshold(cv2.absdiff(prev,gray),25,255,cv2.THRESH_BINARY)[1]
                    score=np.sum(thresh)/(frame.shape[0]*frame.shape[1])
                    buffer.append(bool(score>t.motion_score)); del buffer[:-t.motion_buffer_frames]
                    if not any(buffer): cv2.putText(frame,"Warning: No Motion Detected!",(50,250),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                if analyze_texture(cv2,frame)<t.texture_laplacian_variance: cv2.putText(frame,"Warning: Texture Indicates Statue!",(50,300),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                prev=gray
            cv2.imshow("Frame",frame)
            if cv2.waitKey(1)&0xFF==ord("q"): break
    finally:
        cap.release(); cv2.destroyAllWindows()
    return 0

if __name__=="__main__": raise SystemExit(main())
