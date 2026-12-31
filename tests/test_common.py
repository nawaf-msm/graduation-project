import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import *

class CommonTests(unittest.TestCase):
    def test_paths_are_root_relative(self):
        self.assertEqual(project_path("models","yolov4.cfg").name,"yolov4.cfg")
        self.assertEqual(project_path("models").parent.name,"graduation-project-phase2")
    def test_missing_model_error(self):
        with self.assertRaises(FileNotFoundError): require_files([project_path("models","missing.dat")])
    def test_sorted_images_and_pairing_no_drift(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for n in ("b.jpg","a.png","ignore.txt"): (p/n).write_bytes(b"x")
            imgs=sorted_reference_images(p)
            self.assertEqual([x.name for x in imgs],["a.png","b.jpg"])
            names,encs=pair_names_with_encodings(["A","B"],imgs,[None,"enc-b"])
            self.assertEqual(names,["B"]); self.assertEqual(encs,["enc-b"])
    def test_mouth_threshold(self):
        pts=[(0,0)]*20; pts[3]=(0,0); pts[9]=(0,40); pts[2]=(0,0); pts[10]=(0,40)
        self.assertEqual(mouth_lip_distance(pts),40); self.assertTrue(mouth_is_open(pts))
        self.assertFalse(mouth_is_open([(0,0)]*20))
    def test_direction_and_objects(self):
        self.assertTrue(direction_changed((0,0,0),(16,0,0)))
        self.assertFalse(direction_changed((0,0,0),(15,11,15)))
        self.assertEqual(object_warnings(["person","person","cell phone"]),(2,1,True,True))
    def test_cuda_choice_and_env_thresholds(self):
        self.assertEqual(choose_dnn_backend(True),"cuda"); self.assertEqual(choose_dnn_backend(False),"cpu")
        t=Thresholds.from_env({"EXAM_MOUTH_LIP_DISTANCE_PX":"22","EXAM_MOTION_BUFFER_FRAMES":"30"})
        self.assertEqual(t.mouth_lip_distance_px,22); self.assertEqual(t.motion_buffer_frames,30)

if __name__=="__main__": unittest.main()
