# Smart Shelf AI | Two-week delivery plan

**Goal** Help a user decide which fruit to inspect first. One image produces a visual condition estimate, three scores and a handling suggestion. The proposal requires a CNN with MobileNetV2 transfer learning, an upload interface, confidence scores and storage recommendations. Fruit varieties are a team decision. The form leaves acceptance blank.

## Specification and acceptance checks

| Area | Implementation | Pass condition |
|---|---|---|
| Input | Streamlit upload and camera, manual fruit tag, 8 MB and 16 MP limits | JPG/PNG preview, corrupt file gives a readable error |
| Processing | Pillow orientation, OpenCV resize, NumPy RGB array, shared decoder | Same 224 × 224 input for training and inference |
| Learning | ImageNet MobileNetV2 frozen, training-only flips and rotation, scaling to [-1,1], global average pooling, dropout 25%, three softmax scores | Best validation-loss weights reload from shelf.keras |
| Training | TensorFlow/Keras, Adam 0.001, batch 16, up to 12 epochs, early stopping after 3 stale epochs | Record split sizes, actual epochs and curves |
| Decisions | Highest score wins above or at threshold, otherwise request a retake | Verify class order, cutoff boundary and low-score example |
| Advice | Rule-based inspection and storage messages | No promise of edibility or exact expiry date |
| History | Session-only records with timestamp, tag, score, cutoff and result | Two scans make two rows, CSV has no photos, clear removes rows |
| Evaluation | Pandas tables, scikit-learn metrics, Matplotlib curves and confusion matrix | Report support, precision, recall, F1, macro-F1 and accuracy on untouched test images |
| Deployment | Local Streamlit process, cached model | Restart offline after setup and verify a supported photo on the demo laptop |

## Data decision by Day 2

Aim for 50–100 distinct photos per fruit per class (450–900 for three fruits). This is a planning target, not a statistical minimum. Count independent specimens too. Both teammates label the same 30 candidate images independently, compare disagreements and save the agreed examples. Exclude ambiguous cases.

- Fresh means no visible deterioration under the agreed reference examples.
- Slightly Spoiled means limited visible deterioration supported by the source label or agreed examples. Ripeness, lighting and ordinary peel spots alone are insufficient.
- Spoiled means clear visible decay. Keep unsure cases outside training.
- If data is scarce, prioritise one fruit with all three labels. If no trustworthy middle label exists, discuss a scope revision with the instructor before changing the model.
- Compare 0.50, 0.60, 0.70 and 0.80 on validation. For each record accepted scans / all scans, correct accepted / accepted scans and spoiled images called Fresh. Report undefined rates as N/A. Choose a cutoff before test. Do not hide rejected cases.
- Report scan counts as usage. Measuring waste reduction would require follow-up outcomes and a baseline.

## Work schedule
Budget 3 hours per person per day, 42 each, 84 combined. Machine training may continue unattended. Each row depends on the previous checkpoint unless stated.

| Day | Nasir • application and QA | Ahmed • model and data | Finish line |
|---|---|---|---|
| 1 | Run preview, test upload, start repository | Review two relevant studies, list dataset licenses | Working preview and source log |
| 2 | Independently label pilot and document examples | Check each fruit and label count, compare pilot | Freeze supported fruits and rubric |
| 3 | Collect varied phone photos, assign IDs | Organise sources and remove duplicates | Image manifest |
| 4 | Review leakage, corrupt inputs and split counts | Group split, run audit and resolve failures | Clean train/val/test |
| 5 | Check RGB pipeline, upload and error cases | Run initial frozen baseline | Saved baseline and curves |
| 6 | Load model and verify label order | Inspect validation errors by fruit | End-to-end scan |
| 7 | Test camera and unclear images | Compare cutoffs and record coverage | Midpoint demo |
| 8 | Improve guidance and retake prompts | Try one controlled improvement if needed | Validation comparison |
| 9 | Test history, charts, CSV and clear | Freeze selected model and threshold | Feature freeze |
| 10 | Collect latency and offline restart evidence | Evaluate held-out set once and explain errors | Final metrics |
| 11 | Test difficult inputs, document limitations | Review failures and save example predictions | QA log |
| 12 | Write UI, architecture and testing sections | Write literature, dataset, training and results | Joint report |
| 13 | Build slides, record backup demo | Check references, reproducibility and viva answers | Timed rehearsal |
| 14 | Verify clean install, archive code and instructions | Verify model, reports and submission contents | Submit after joint review |

## Advanced features to verify on real data

The queue, blur warning and Grad-CAM are implemented. Test focus on paired sharp and blurred shots from the demo camera. Check heatmaps for background bias. Confirm review status survives navigation and appears in exports.

Defer accounts, cloud deployment, object detection, exact remaining days and automatic fruit recognition. Each adds testing or new labels.

## Submission and viva
Deliver source, dependency files, model, class order, permitted sample images, source log, evaluation charts, report, slides and backup video. Exclude the virtual environment and private uploads. Cite dataset creators and disclose coding assistance according to course rules.

Demo in three minutes. Explain the waste problem (20 s), upload one unseen fruit (40 s), discuss scores and a retake (30 s), export history (20 s), show the confusion matrix and one error (45 s), and explain limitations (25 s). If no uncertain example is available, clearly demonstrate the threshold control as an illustration.
