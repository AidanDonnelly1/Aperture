# Aperture — PDF Report Outline

> Team: Aidan Donnelly, Ben Javier, Dan Gagnier
> Course: (fill in course name/number)
> Date: April 2026

---

## Section 1 — Title & Abstract (half page)

- **Title:** Aperture: Parking Spot Occupancy Detection Using Fine-Tuned YOLOv8
- **Abstract (~150 words):** Summarize the problem (detecting empty vs. occupied parking spots from overhead images), the approach (fine-tuning YOLOv8n on PKLot), key results (mAP50 = X.XX, precision = X.XX, recall = X.XX), and the conclusion (the system accurately classifies parking occupancy in varied weather conditions using only a single overhead camera).

---

## Section 2 — Problem Definition & Motivation (≈ 0.5–1 page)

- **Problem statement:** Parking lot management traditionally requires human monitoring or expensive per-spot sensors. Vision-based systems offer a cheaper, scalable alternative using existing camera infrastructure.
- **Task definition:** Binary object detection — given an overhead image, detect every parking spot and classify each as *empty* (class 0) or *occupied* (class 1).
- **Why it matters:**
  - Reduces fuel waste from drivers circling lots
  - Reduces infrastructure cost vs. sensor-per-spot systems
  - Scalable to any lot with an overhead camera
- **Scope:** Static overhead-camera images; no real-time video pipeline required for this deliverable.

---

## Section 3 — Dataset (≈ 0.5 page)

- **PKLot dataset** — Almeida et al., 2015 (cite: Expert Systems with Applications 42(11):4937–4949)
- 12,416 overhead images of two university parking lots (PUCPR and UFPR)
- Three weather conditions: sunny, cloudy, rainy — natural diversity, no augmentation needed
- License: CC BY 4.0

| Split | Images |
|-------|--------|
| Train | 8,691  |
| Val   | 2,483  |
| Test  | 1,242  |

- **Annotation format conversion:** `data/prepare.py` converts COCO format (absolute x, y, w, h) to YOLO format (normalized center x, center y, w, h). Include a short description of the conversion math.
- **Class balance:** Report empty vs. occupied annotation counts per split (add actual numbers after running `python data/prepare.py`).

---

## Section 4 — Methodology & Technical Approach (≈ 1–1.5 pages)

### 4.1 Model Selection

Parking spot detection is fundamentally an object detection problem, and we needed something that could run on consumer hardware without a GPU. That ruled out two-stage detectors like Faster R-CNN early on. They require two separate forward passes through the network, which makes them too slow for real-time use on a laptop. Single-stage detectors solve this by predicting bounding boxes and class labels in one pass. YOLO is the most widely adopted single-stage architecture, and while SSD and RetinaNet are both viable alternatives, neither has the same ecosystem support. When the architectural differences between models are small, tooling and documentation end up being the deciding factor.

We went with Ultralytics YOLOv8 specifically because of how mature the framework is. Ultralytics built a Python training API around the YOLO architecture that handles data loading, augmentation, learning rate scheduling, checkpointing, and evaluation all out of the box. That meant we could focus entirely on the problem rather than writing training infrastructure from scratch. YOLOv8 also moved to an anchor-free design, which removes the need to manually tune anchor box sizes for a new dataset.

Within the YOLOv8 family there are five size variants ranging from nano to extra-large. We chose nano because the task really does not need a large model. Empty versus occupied is a visually simple binary classification and the spots themselves are large consistent shapes that do not require deep feature extraction to tell apart. Nano also has the smallest computational footprint, which was a hard requirement given that the demo needed to run on a laptop without a GPU.

The two output classes are:

| Class ID | Label | Description |
|----------|-------|-------------|
| 0 | `empty` | Parking spot with no vehicle present |
| 1 | `occupied` | Parking spot with a vehicle present |

### 4.2 Fine-Tuning Procedure

Fine-tuning takes a model pretrained on a large general dataset and continues training it on your specific data. YOLOv8n comes pretrained on COCO, so it already understands general shapes and features before seeing a single parking lot image. We just teach it the specifics of our task from there, which requires far less data and compute than training from scratch.

We trained for 10 epochs using SGD with a learning rate of 0.01, a batch size of 16, and an input resolution of 640 by 640 pixels. These are the Ultralytics defaults for fine-tuning and standard starting points for this type of task. We did not add custom augmentation because PKLot already covers sunny, cloudy, and rainy conditions, so the natural diversity in the dataset is sufficient.

### 4.3 Pipeline Diagram
```
archive.zip (PKLot COCO)
       │
       ▼
data/prepare.py  →  data/processed/{train,val,test}/{images,labels}
                     data/dataset.yaml
       │
       ▼
models/train.py  →  models/weights/best.pt
       │
       ▼
inference/detector.py  →  ParkingDetector.detect(frame)
                           → List[SpotResult(id, bbox, status, confidence)]
       │
       ▼
demo.py  →  annotated images + metrics printout
```

### 4.4 Inference Wrapper
- `ParkingDetector` class loads `.pt` weights and exposes a single `detect(frame)` method
- Returns `SpotResult` dataclasses with bounding box, status string, and confidence score
- Decoupled from training: downstream code never imports Ultralytics directly

---

## Section 5 — Experiments & Evaluation (≈ 1 page)

### 5.1 Metrics
- **mAP50** (mean Average Precision at IoU=0.50) — primary metric, standard for object detection
- **mAP50-95** — stricter localization metric
- **Precision** — fraction of predicted spots that are correct
- **Recall** — fraction of actual spots that were found
- **Per-class AP50** — separate scores for *empty* and *occupied*

### 5.2 Baseline
- **Untrained YOLOv8n (random weights):** Run `models/evaluate.py` on `yolov8n.pt` directly before fine-tuning. This establishes a floor — any fine-tuned score above this validates that training helped.
- Alternatively, compare against the original COCO-pretrained weights applied to PKLot without fine-tuning.

### 5.3 Results Table (fill in after training)

| Model | mAP50 | mAP50-95 | Precision | Recall |
|-------|-------|----------|-----------|--------|
| YOLOv8n (no fine-tune) | — | — | — | — |
| YOLOv8n (fine-tuned, 30 epochs) | **—** | — | — | — |

Per-class AP50:

| Class | AP50 |
|-------|------|
| empty | — |
| occupied | — |

### 5.4 Discussion
- Discuss which class is harder and why (e.g., occupied spots have more visual variability — different car colors/sizes).
- Discuss weather condition performance if you can break it out.
- **Limitations:**
  - Model trained on two specific parking lots — may not generalize to all lot geometries or camera angles
  - 640×640 input resolution may miss very small spots in wide-angle images
  - No real-time video evaluation — only static frame inference

---

## Section 6 — Ethical Considerations & AI Usage Disclosure (≈ 0.5 page)

### 6.1 Ethical Considerations
- **Privacy:** Overhead cameras capture vehicle license plates and potentially pedestrians. A deployed system should apply license plate blurring and comply with relevant privacy laws (e.g., GDPR, CCPA).
- **Bias:** PKLot was collected at two Brazilian universities. The model may perform worse at lots with different configurations, lighting conditions, or vehicle types common in other regions. Evaluation on geographically diverse data is needed before wider deployment.
- **Misuse:** Occupancy detection data could theoretically be used to track individual vehicle movements over time. Access to the data stream should be restricted appropriately.
- **Accessibility:** Accurate open-spot detection benefits all drivers but especially those with mobility impairments who need closer spots — a fairness-positive application.

### 6.2 AI Usage Disclosure
- State which parts of the project used AI assistance (e.g., Claude Code for code scaffolding, GitHub Copilot for boilerplate).
- Clarify that all model training, hyperparameter decisions, and analysis were performed by the team.
- Example disclosure: *"Claude Code (Anthropic) was used to assist with code structure and documentation. All ML design decisions, hyperparameter tuning, and result analysis were performed by the team."*

---

## Section 7 — Conclusion (≈ 0.25 page)

- Restate what was built: a fine-tuned YOLOv8n model that detects and classifies parking spots from overhead images.
- Summarize performance in one sentence (fill in actual numbers).
- Note the most important limitation.
- One sentence on a natural next step (e.g., real-time video, multi-camera fusion, routing to nearest open spot).

---

## Section 8 — References

- Almeida, P. R. L. et al. (2015). PKLot – A robust dataset for parking lot classification. *Expert Systems with Applications*, 42(11), 4937–4949.
- Jocher, G. et al. (2023). Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics
- Redmon, J. & Farhadi, A. (2018). YOLOv3: An Incremental Improvement. *arXiv:1804.02767*
- (Add any other papers you cite in the methodology)

---

## Figures to Include

| Figure | Where | How to generate |
|--------|-------|-----------------|
| Sample PKLot images (sunny/cloudy/rainy) | Section 3 | Pick 3 from `data/processed/test/images/` |
| Pipeline diagram | Section 4.3 | Copy the ASCII diagram above or draw in a tool |
| Example prediction overlay (green=empty, red=occupied, yellow=GT) | Section 5 | Screenshot from `python demo.py` |
| Training loss curve | Section 5 | `models/runs/pklot_v1/results.png` (generated by Ultralytics) |
| Precision-Recall curve | Section 5 | `models/runs/pklot_v1/PR_curve.png` (generated by Ultralytics) |

---

## Checklist Before Submission

- [ ] Run `python data/prepare.py` and record class counts per split
- [ ] Run `python models/train.py` (30 epochs) and save `models/weights/best.pt`
- [ ] Run `python demo.py --score-only` and fill in the results table in Section 5.3
- [ ] Fill in the baseline row (evaluate pre-fine-tune weights)
- [ ] Grab `results.png` and `PR_curve.png` from the training run folder
- [ ] Take a screenshot from `demo.py` for the prediction overlay figure
- [ ] Fill in abstract numbers
- [ ] Add course name/number to title page
- [ ] Review AI usage disclosure — update if other tools were used
