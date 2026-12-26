import unittest
from core import decision, decode
import numpy as np
import cv2

class Checks(unittest.TestCase):
    def test_low(self):
        self.assertEqual(decision([.4,.4,.2],.7)[0],"Uncertain")
    def test_order(self):
        for label, scores in zip(["Fresh","Slightly Spoiled","Spoiled"],np.eye(3)):
            self.assertEqual(decision(scores,.7)[0],label)
    def test_rgb(self):
        x = np.full((25,25,3),[10,20,30],dtype=np.uint8)
        y = decode(cv2.imencode(".png",x)[1].tobytes())
        self.assertEqual(y.shape,(224,224,3))
        self.assertEqual(y[0,0].tolist(),[30,20,10])
    def test_invalid(self):
        with self.assertRaises(OSError):
            decode(b"invalid")
