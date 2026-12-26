"""Small, isolated software checks. Never read real test images."""
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from core import FOLDERS, LABELS
from prepare import audit, SPLITS
from validate import compare
from inference import load_run
import train

APP = str(Path(__file__).resolve().with_name("app.py"))


class Checks(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(redirect_stdout(StringIO()))

    def test_empty_audit(self):
        with self.assertRaises(ValueError) as error:
            audit("empty.csv")
        for split in SPLITS:
            for label in FOLDERS:
                self.assertIn(f"data/{split}/{label}", str(error.exception))
        self.assertTrue(pd.read_csv("empty.csv").empty)

    def test_manifest_preserves_images(self):
        for i, split in enumerate(SPLITS):
            for j, label in enumerate(FOLDERS):
                folder = Path("data", split, label)
                folder.mkdir(parents=True)
                cv2.imwrite(str(folder / f"apple_0{i}.png"), np.full((14,14,3), 10*i+j, np.uint8))
        files = {p: p.read_bytes() for p in Path("data").rglob("*.png")}
        audit("new.csv")
        df = pd.read_csv("new.csv", dtype={"group": str})
        self.assertEqual(df.label_name.tolist(), LABELS * 3)
        self.assertEqual(df.group.unique().tolist(), ["00","01","02"])
        with self.assertRaises(FileExistsError):
            audit("new.csv")
        self.assertEqual(files, {p: p.read_bytes() for p in Path("data").rglob("*.png")})

    def test_test_lock_and_run_reuse(self):
        folder = Path("runs/baseline")
        folder.mkdir(parents=True)
        for action in ["test", "fit"]:
            with patch("sys.argv", ["train.py", action]), patch("train.audit") as scan:
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    train.main()
                scan.assert_not_called()

    def test_validation_limits(self):
        df = pd.DataFrame([[.4,.3,.3,2,"val"]], columns=LABELS+["label","split"])
        result = compare(df)
        self.assertTrue(result.accepted_accuracy.isna().all())
        self.assertTrue(result.coverage.eq(0).all())
        for bad in [df.assign(split="test"), df.assign(label=4), df.assign(Fresh=np.nan)]:
            with self.assertRaises(ValueError):
                compare(bad)

    def test_reload_rejects_changed_weights(self):
        Path("metadata.json").write_text(json.dumps(dict(labels=LABELS, threshold=.7,
                                                        fruits=["banana"],digest="0"*64)))
        Path("shelf.keras").write_bytes(b"untrusted")
        with self.assertRaisesRegex(ValueError, "Weights"):
            load_run(Path("."))

    def test_bad_upload_and_preview(self):
        with patch("streamlit.file_uploader",return_value=BytesIO(b"corrupt")):
            ui = AppTest.from_file(APP).run()
            self.assertTrue(ui.error)
            self.assertFalse(ui.exception)
        png = cv2.imencode(".png", np.zeros((24,31,3), np.uint8))[1].tobytes()
        with patch("streamlit.file_uploader",return_value=BytesIO(png)):
            ui.run()
            self.assertTrue(ui.button[0].disabled)
            self.assertFalse(ui.session_state["rows"])

    def test_history_export(self):
        ui = AppTest.from_file(APP).run()
        ui.session_state["rows"] = [dict(item="S0001", result="Uncertain", reviewed=True,
                                         fruit="orange", top_score=.49, photo=b"excluded")]
        with patch("streamlit.download_button") as export:
            ui.sidebar.radio[0].set_value("History").run()
            df = pd.read_csv(StringIO(export.call_args.args[1]))
            self.assertEqual(df.item.iloc[0], "S0001")
            self.assertTrue(df.reviewed.iloc[0])
            self.assertFalse(set(df.columns) & {"photo", "image", "raw"})
