"""YOLOv4 person/phone plus landmark monitoring (original program B).

Algorithms/default thresholds preserved. Reliability changes: root-relative
paths, explicit frame argument for head pose, CUDA detection with CPU fallback,
configurable thresholds, missing-file errors, and camera cleanup.
"""
from __future__ import annotations
from common import Thresholds, choose_dnn_backend, direction_changed, mouth_is_open, object_warnings, project_path, require_files

def mouth_open(landmarks, threshold=30.0):
    return mouth_is_open([(landmarks.part(n).x,landmarks.part(n).y) for n in range(48,68)],threshold)

def get_face_direction(cv2,np,landmarks,frame):
    model=np.array([(0.0,0.0,0.0),(0.0,-330.0,-65.0),(-225.0,170.0,-135.0),(225.0,170.0,-135.0),(-150.0,-150.0,-125.0),(150.0,-150.0,-125.0)])
    image=np.array([(landmarks.part(i).x,landmarks.part(i).y) for i in (30,8,36,45,48,54)],dtype="double")
    size=frame.shape; focal=size[1]; center=(size[1]//2,size[0]//2)
    camera=np.array([[focal,0,center[0]],[0,focal,center[1]],[0,0,1]],dtype="double")
    success,rotation,translation=cv2.solvePnP(model,image,camera,np.zeros((4,1)))
    if not success: raise RuntimeError("Head-pose solvePnP failed")
    proj=np.hstack((cv2.Rodrigues(rotation)[0],translation))
    return tuple(float(np.squeeze(np.asarray(a))) for a in cv2.decomposeProjectionMatrix(proj)[6])

def configure_dnn_backend(cv2, net):
    cuda=False
    try:
        cuda=cv2.cuda.getCudaEnabledDeviceCount()>0
    except Exception:
        cuda=False
    choice=choose_dnn_backend(cuda)
    if choice=="cuda":
        try:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            return "cuda"
        except Exception:
            pass
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return "cpu"

def main():
    import cv2,dlib,numpy as np
    t=Thresholds.from_env()
    predictor_path=project_path("models","shape_predictor_68_face_landmarks.dat")
    weights=project_path("models","yolov4.weights"); cfg=project_path("models","yolov4.cfg")
    objects=project_path("models","Objects.txt")
    require_files([predictor_path,weights,cfg,objects])
    detector=dlib.get_frontal_face_detector(); predictor=dlib.shape_predictor(str(predictor_path))
    net=cv2.dnn.readNet(str(weights),str(cfg)); backend=configure_dnn_backend(cv2,net)
    print(f"YOLOv4 backend: {backend}")
    classes=[x.strip() for x in objects.read_text(encoding="utf-8").splitlines() if x.strip()]
    layers=net.getLayerNames(); output=[layers[i-1] for i in net.getUnconnectedOutLayers()]
    cap=cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Could not open default camera (index 0)")
    initial=None
    try:
        while True:
            ret,frame=cap.read()
            if not ret: break
            height,width=frame.shape[:2]; gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); faces=detector(gray)
            blob=cv2.dnn.blobFromImage(frame,0.00392,(416,416),(0,0,0),True,crop=False)
            net.setInput(blob); outs=net.forward(output)
            boxes=[]; confidences=[]; class_ids=[]
            for out in outs:
                for detection in out:
                    scores=detection[5:]; class_id=int(np.argmax(scores)); confidence=float(scores[class_id])
                    if confidence>t.yolo_confidence:
                        cx,cy=int(detection[0]*width),int(detection[1]*height)
                        w,h=int(detection[2]*width),int(detection[3]*height)
                        boxes.append([int(cx-w/2),int(cy-h/2),w,h]); confidences.append(confidence); class_ids.append(class_id)
            indices=cv2.dnn.NMSBoxes(boxes,confidences,score_threshold=t.yolo_nms_score,nms_threshold=t.yolo_nms_iou) if boxes else []
            selected=[int(i) for i in indices.flatten()] if len(indices)>0 else []
            _,_,person_warning,phone_warning=object_warnings(classes[class_ids[i]] for i in selected)
            for i in selected:
                x,y,w,h=boxes[i]; label=f"{classes[class_ids[i]]}: {confidences[i]:.2f}"
                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
                cv2.putText(frame,label,(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),2)
            if len(faces)==0:
                cv2.putText(frame,"Warning: No Face Detected!",(50,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            for face in faces:
                lm=predictor(gray,face)
                for n in range(68): cv2.circle(frame,(lm.part(n).x,lm.part(n).y),2,(0,255,0),-1)
                if mouth_open(lm,t.mouth_lip_distance_px): cv2.putText(frame,"Warning: Mouth Open!",(50,100),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                direction=get_face_direction(cv2,np,lm,frame)
                if initial is None: initial=direction
                elif direction_changed(initial,direction,t): cv2.putText(frame,"Warning: Face Direction Changed!",(50,150),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            if person_warning: cv2.putText(frame,"Warning: More than one person detected!",(50,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            if phone_warning: cv2.putText(frame,"Warning: Phone detected!",(50,100),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            cv2.imshow("Camera",frame)
            if cv2.waitKey(1)&0xFF==ord("q"): break
    finally:
        cap.release(); cv2.destroyAllWindows()
    return 0

if __name__=="__main__": raise SystemExit(main())
