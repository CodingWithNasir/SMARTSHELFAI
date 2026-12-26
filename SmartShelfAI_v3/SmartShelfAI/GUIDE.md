# Smart Shelf AI • Technical guide and viva

## How an image becomes a task

1. The scanner in app.py collects a manual fruit tag and a single JPEG or PNG. Upload is the fallback when camera permission is unavailable.
2. core.py checks format and size, applies EXIF rotation, converts to RGB and resizes to 224 × 224. The OpenCV focus warning uses Laplacian variance below 65. Mean brightness outside 50–220 triggers a lighting warning. These provisional rules can misread smooth peels. They never assign freshness.
3. prepare.py builds a group-aware split and checks identical decoded inputs. train.py applies flips and rotation during training. The network rescales pixels once to [-1, 1]. Frozen ImageNet MobileNetV2 features pass through global average pooling, 25% dropout and a three-output softmax. Adam trains the head. Early stopping restores the best validation-loss weights.
4. validate.py compares cutoffs. Freeze records label order, fruits, threshold and a model digest. inference.py checks metadata, digest and input/output shapes before inference. Use trusted local files only. Grad-CAM weights the last feature maps by gradients of the top class logit. Bright regions may reflect backgrounds or lighting.
5. A below-cutoff scan goes to Retake. Other pending scans are ordered Spoiled, Slightly Spoiled, Fresh. Each click creates one record. Reviewing closes the task and preserves the result. A new photo creates another ID. Export includes scores, threshold, run and review status. Refreshing or closing the session can erase history.

## Test record

Run the unittest command in README.md. The original four tests cover decoding, RGB order, label order and abstention. Eight additional tests cover input size, metadata, quality, cutoff boundaries, review priority, grouped planning, duplicate and overlap rejection, plus preview navigation and session controls.

Seven more checks exercise partial and read-only audits, existing run protection, the evaluation lock, malformed validation data, changed weights, invalid uploads and CSV privacy. All 19 passed under Linux with Python 3.11.18. The local health check returned HTTP 200 and ok. An isolated one-epoch CPU trial used 30 generated noise images in ten groups and ImageNet weights. It verified file generation, freeze, held-out evaluation, reload and heatmap computation. All trial artifacts are excluded. No real-world performance is established.

Before the demonstration, repeat setup on Windows Python 3.11. Check camera permission granted and denied, scan several unseen photos, compare predictions to independently reviewed labels, open Grad-CAM, review a task and inspect the exported CSV. Record warm inference time separately from startup. Check the confusion matrix for Spoiled examples called Fresh. Document mistakes and abstentions.

## Viva practice

**Nasir — What does the interface do?** I select the fruit and provide a photo. The app checks quality, shows three scores and places low-confidence scans in a retake list. I can review tasks and export a session.

**Ahmed — Why transfer learning?** A pretrained network already extracts edges, shapes and textures. We freeze those layers to reduce training work and learn a smaller classifier for our three visual labels.

**Why group photographs?** Different angles of the same apple can look very similar. Keeping one apple in a single split makes evaluation more realistic.

**How do you choose a threshold?** Compare accepted accuracy against coverage and serious mistakes on validation data. A stricter cutoff can reject too many photos. Reserve the test set for final evaluation.

**What does macro F1 mean?** Compute F1 for each class from precision and recall, then average the three values equally. A large Fresh class cannot dominate this average.

**Can a fresh prediction guarantee safety or prove waste reduction?** No. The model only estimates visible condition. To measure waste reduction we would need observed disposal outcomes and a baseline.
