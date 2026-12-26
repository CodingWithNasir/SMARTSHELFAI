from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from core import LABELS, quality, queue, validate_meta, decode
from prepare import inventory, plan
from validate import compare

APP = str(Path(__file__).with_name("app.py").resolve())


class Workflow(unittest.TestCase):
    def test_bad_metadata(self):
        with self.assertRaises(ValueError):
            validate_meta(dict(labels=LABELS[::-1], fruits=["apple"], threshold=.7))

    def test_limits(self):
        with self.assertRaises(ValueError):
            decode(bytes(8*1024**2+1))

    def test_quality(self):
        self.assertEqual(len(quality(np.zeros((224,224,3), np.uint8))), 2)

    def test_cutoffs(self):
        df = pd.DataFrame([[.7,.2,.1,2]], columns=LABELS+["label"])
        report = compare(df)
        self.assertEqual(report.spoiled_as_fresh.tolist(), [1,1,1,0])
        self.assertTrue(pd.isna(report.accepted_accuracy.iloc[-1]))

    def test_queue(self):
        rows = [dict(result=x, reviewed=False) for x in LABELS+["Uncertain"]]
        self.assertEqual(queue(rows), rows[2::-1])
        self.assertEqual(queue(rows, True), rows[3:])
        rows[2]["reviewed"] = True
        self.assertEqual(queue(rows), rows[1::-1])

    def test_groups(self):
        df = pd.DataFrame([["apple",str(i),j,"raw"] for i in range(20) for j in range(3)],
                          columns=["fruit","group","label","split"])
        result = plan(df)
        self.assertEqual(result.groupby("group").split.nunique().max(), 1)
        self.assertEqual(result.split.value_counts().tolist(), [42,9,9])

    def test_leakage(self):
        with TemporaryDirectory() as t, chdir(t):
            image = np.zeros((20,20,3), np.uint8)
            for split in ["train","val"]:
                folder = Path("data",split,"fresh")
                folder.mkdir(parents=True)
                cv2.imwrite(str(folder/"apple_01.png"),image)
            with self.assertRaisesRegex(ValueError,"across splits"):
                inventory()
            (folder/"apple_01.png").rename(folder/"apple_02.png")
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                inventory()

    def test_preview(self):
        with TemporaryDirectory() as t, chdir(t):
            ui = AppTest.from_file(APP).run()
            self.assertTrue(any("Preview mode" in i.value for i in ui.info))
            ui.radio[0].set_value("Camera").run()
            self.assertTrue(ui.get("camera_input"))
            ui.radio[0].set_value("Upload").run()
            self.assertTrue(ui.get("file_uploader"))
            ui.session_state["rows"] = [dict(item="S0001", fruit="apple", result="Fresh",
                                             top_score=.9, reviewed=False)]
            for page in ["Dashboard","About","Model analytics","Smart Shelf","History"]:
                ui.sidebar.radio[0].set_value(page).run()
                self.assertFalse(ui.exception)
                if page == "Smart Shelf":
                    ui.button[0].click().run()
                    self.assertTrue(ui.session_state["rows"][0]["reviewed"])
            self.assertTrue(ui.get("download_button"))
            ui.button[0].click().run()
            self.assertFalse(ui.session_state["rows"])
