# Smart Shelf AI | SE-314L
SSUET • Software Engineering • 2024F • Section C • Engr. Samrah Shafique

Muhammad Ahmed Rao (GL, 2024F-BSE-050) and NASIR UDDIN MEHMOOD (2024F-BSE-158)

Start with the preview. No photos, trained model or measured performance are bundled. Read PLAN.md for the schedule. The original implementation brief is archived in CODEX_PROMPT.txt. See GUIDE.md for architecture, testing and viva practice.

## 1. Preview on Windows
Install 64-bit Python 3.11. Extract the ZIP. Double-click Start_Windows.bat for an online preview setup, or follow the commands below. Open the folder containing app.py in VS Code and open a PowerShell terminal there. Run once.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest
```

Start or restart the app with this command.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost --server.port 8501
```

Open http://localhost:8501 in the same computer's browser. Allow camera access or upload an image. Stop with Ctrl+C. If busy, change 8501 to 8502 in both places. If py is unavailable, use python after checking python --version. On macOS/Linux use python3.11 -m venv .venv and substitute .venv/bin/python for the Windows executable. No database, API key or separate backend is required.

## 2. Prepare the dataset
Use one whole fruit per photo. Start with apple, banana and orange as editable suggestions. Change FRUITS in core.py to match actual lowercase single-word fruit names. Keep only supported fruits in the menu. Check image permissions, document sources and keep a source-to-ID log outside data. Review the actual labels before mapping them. Avoid duplicate backgrounds specific to one class.

If you already have a split, use the nine train, val and test folders provided and skip the automatic split step. Split by physical fruit or source recording first, aiming for 70% train, 15% val and 15% test. All frames from the same recording or specimen must stay together even across freshness stages. Assign a stable ID per specimen or source group. Example paths follow.

- data/train/fresh/apple_001_front.jpg
- data/val/slightly_spoiled/apple_103_side.png
- data/test/spoiled/apple_204_top.jpg

Repeat for every fruit, class and split. Place images directly inside each class folder. The filename starts with fruit_ID followed by an optional underscore and view. Do not put underscores inside IDs. The audit checks identical decoded images, group overlap and missing classes for represented fruits. Manually review near duplicates and confirm the menu matches the dataset. Never use mixed fresh and rotten photos as the middle label.

### Automatic split for unsorted photos
Place real, independently reviewed images into data/raw/fresh, data/raw/slightly_spoiled and data/raw/spoiled. Use the same filename convention. Give the same fruit the same ID throughout its life. Use distinct view suffixes. Keep IDs unique across sources within each fruit variety. You need at least three independent groups for each variety and label. Aim for substantially more. The planner approximates 70/15/15 while keeping groups intact. Small or uneven groups may force different proportions.

```powershell
.\.venv\Scripts\python.exe prepare.py
```

Check split_plan.csv and the printed counts. Inspect the original images for crops, duplicates, bad labels and background cues. When satisfied, run the following to copy photos to empty split folders. The originals remain in place.

```powershell
.\.venv\Scripts\python.exe prepare.py --copy
```

## 3. Train and evaluate
Stop the server or open a second terminal in the same folder. First training needs internet for ImageNet weights. CPU is sufficient for a small trial. If slow, run the same scripts on a GPU runtime with compatible packages and copy the entire frozen run folder back.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv\Scripts\python.exe train.py audit
.\.venv\Scripts\python.exe train.py fit --epochs 12
```

Audit is read-only by default. It lists zero counts for missing inputs and rejects unknown folders, unreadable photos, duplicate decoded images and cross-split groups. It checks test files for integrity and overlap without scoring them. Only the final test command predicts on held-out data. To save a dry-run manifest, choose an unused filename.

```powershell
.\.venv\Scripts\python.exe train.py audit --manifest manifest.csv
```

The manifest records path, fruit, group ID (group), split, numeric label, label_name and decoded-image digest. Missing classes still produce a partial manifest or header-only file and a failed audit. Resolve invalid files and duplicates before exporting. Existing manifest names are refused.

 Training saves a snapshot and all outputs under runs/baseline. An existing run cannot be overwritten. For a new experiment add --run trial2 to fit, freeze and test, and use runs/trial2 for validation. If a download fails, use a new run name after restoring internet.

Check accuracy.png, loss.png, learning.png, history.csv and validation.csv in the run folder. IDs 0, 1 and 2 mean Fresh, Slightly Spoiled and Spoiled. Compare four cutoffs using validation photos only.

```powershell
.\.venv\Scripts\python.exe validate.py runs/baseline
```

With no path, validate.py reads reports/validation.csv. You can also supply a CSV path directly. This version keeps each new validation.csv inside its own run to protect earlier results. Required columns are label (0, 1, 2) and one score column per class in the order Fresh, Slightly Spoiled, Spoiled. If present, split must be val.

Review coverage (accepted divided by total), accuracy among accepted images and spoiled images called Fresh. Zero accepted images makes accepted accuracy undefined. Choose a cutoff before final testing. The 0.70 below is an example. Replace it with your choice from 0.50, 0.60, 0.70 or 0.80. Freeze writes metadata.json once. Test checks the frozen model and unchanged dataset before producing test.csv and confusion.png. Run test only for your final model. The test metrics cover all images before applying the cutoff.

```powershell
.\.venv\Scripts\python.exe train.py freeze --threshold 0.70
.\.venv\Scripts\python.exe train.py test
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost --server.port 8501
```

For a demo laptop install requirements-ml.txt and copy the trusted frozen run folder under runs. The sidebar selects among frozen runs, newest freeze first. Standalone models without metadata stay disabled. An override in Scanner applies only to the session. Review History before exporting and closing the tab.

## References
- https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2
- https://docs.streamlit.io/develop/concepts/architecture/run-your-app
- https://www.fda.gov/food/buy-store-serve-safe-food/selecting-and-serving-produce-safely
- Candidate two-class images only, https://data.mendeley.com/datasets/bdd69gyhv8/1
