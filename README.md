
# PCBVision AI — PCB Defect Detection

<p align="center">
  <img src="docs/pcbvision-inspection-result.png" alt="PCBVision AI Detection Result" width="850">
</p>

<p align="center">
  <b>AI-Powered PCB Inspection and Defect Detection</b>
  <br>
  Computer Vision | Deep Learning | Flask | Hugging Face
</p>

---

## Overview

**PCBVision AI** is a computer vision-based application designed to detect and visualize defects in Printed Circuit Boards (PCBs).

The application allows users to upload PCB images, process them through a hosted AI inference API, and visualize detected defects with bounding boxes, class labels, and confidence scores.

The platform also provides model comparison analytics, helping users compare the detection confidence of multiple object detection models on the same PCB image.

## Project Links

| Resource | Link |
|---|---|
| Kaggle Training Notebook | [PCB Fault Part Detection](https://www.kaggle.com/code/pravinpatil105/pcb-fault-part-detection) |
| Hugging Face API | [PCB Defect Detection API](https://huggingface.co/spaces/PravinPatil007/pcb-defect-detection-api) |
| Model Repository | [PravinPatil007/pcb-defect-detection-api](https://huggingface.co/PravinPatil007/pcb-defect-detection-api/tree/main) |
| Dataset | [Deep PCB](https://www.kaggle.com/datasets/tphclunpeaconist/deeppcb) |
| Developer Portfolio | [pravinpatil.netlify.app](https://pravinpatil.netlify.app/) |
| GitHub Profile | [PravinPatil07](https://github.com/PravinPatil07) |

## Features

- PCB image upload and preview
- AI-powered PCB defect detection
- Bounding-box visualization
- Defect classification and confidence scores
- Multiple model inference and comparison
- Best-model identification
- Model-wise confidence analytics
- Detection summary dashboard
- Inference-time measurement
- Image zoom functionality
- Downloadable annotated detection output
- Responsive dark-themed interface

## Detected Defect Classes

The detection output includes defect categories such as:

- Missing Hole
- Mouse Bite
- Open Circuit
- Short
- Spur
- Spurious Copper

The exact classes depend on the labels supported by the trained models.

## Model Comparison

PCBVision AI currently displays inference results from the following model configurations:

| Model | Description |
|---|---|
| FasterRCNN | Region-based object detection |
| Fusion | Combined detection model |
| YOLO11m | Medium YOLO object detection model |
| YOLO11s | Small YOLO object detection model |

The dashboard displays a separate confidence chart for each model and highlights the best-performing model for the submitted image.

### Example Detection Results

The following values represent an example inference displayed by the application.

| Model | Average Detection Confidence | Defects Detected |
|---|---:|---:|
| FasterRCNN | 99.88% | 9 |
| Fusion | 99.76% | 9 |
| YOLO11m | 81.80% | 9 |
| YOLO11s | 80.37% | 9 |

**Example inspection summary:**

- Best Confidence: 99.88%
- Defects Found: 9
- Inference Time: Approximately 635 ms
- Models Completed: 4

> These values are from a sample prediction and are not guaranteed benchmark results. Detection confidence represents the confidence returned by the model for detected objects. It is not a calibrated probability of overall image correctness.

## Screenshots

Project screenshots are available in the `docs/` directory.

### 1. PCB Image Input

![PCB Input](docs/pcbvision-input.jpg)

### 2. PCB Defect Detection Output

![PCB Detection Output](docs/pcbvision-inspection-result.png)

### 3. Inspection Analytics and Model Comparison

![PCBVision Analytics](docs/pcbvision-analytics.png)
![PCBVision Analytics](docs/pcbvision-analytics_1.png)

## Project Architecture

```text
PCBVision AI
│
├── Frontend
│   ├── HTML
│   ├── CSS
│   └── JavaScript
│
├── Backend
│   └── Flask
│
├── AI Inference
│   └── Hugging Face API
│
├── Model Training
│   └── Kaggle Notebook
│
└── Visualization
    ├── Detection Bounding Boxes
    ├── Confidence Scores
    └── Model Comparison Analytics
```

## Repository Structure

```text
PCBVision-AI/
│
├── app.py
├── app.js
├── style.css
├── templates/
│   └── index.html
│
├── static/
│   └── assets/
│
├── docs/
│   ├── pcbvision-input.png
│   ├── pcbvision-inspection-result.png
│   └── pcbvision-analytics.png
│
├── requirements.txt
└── README.md
```

The structure above is a suggested layout. Update it if your actual repository uses different filenames or folders.

## Model Training

The model training code, experiments, and model development are hosted on Kaggle.

**Training Notebook:**

[PCB Fault Part Detection — Kaggle](https://www.kaggle.com/code/pravinpatil105/pcb-fault-part-detection)

The trained models and API implementation are maintained through Hugging Face.

**Hugging Face Repository:**

[PCB Defect Detection API](https://huggingface.co/PravinPatil007/pcb-defect-detection-api/tree/main)

Large datasets and model weights are hosted externally rather than duplicated in the website repository.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend and AI integration |
| Flask | Web application and API communication |
| Computer Vision | PCB image analysis |
| Deep Learning | Defect detection |
| FasterRCNN | Object detection |
| YOLO11 | Object detection |
| Hugging Face Spaces | Hosted inference API |
| Kaggle | Model training and experimentation |
| HTML | Website structure |
| CSS | UI design and styling |
| JavaScript | Frontend interaction and analytics |

## Running Locally

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd PCBVision-AI
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual website repository URL.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API

The inference service is hosted on Hugging Face:

[PCB Defect Detection API](https://huggingface.co/spaces/PravinPatil007/pcb-defect-detection-api)

Configure the API endpoint and authentication according to your Flask backend implementation.

Do not expose private API tokens in frontend JavaScript or commit them to GitHub.

### 5. Run the Application

```bash
python app.py
```

Open the local URL displayed in the terminal.

## API and Deployment

The hosted inference API is deployed using Hugging Face Spaces.

**API Space:**

https://huggingface.co/spaces/PravinPatil007/pcb-defect-detection-api

**Model / Repository Identifier:**

`PravinPatil007/pcb-defect-detection-api`

Refer to the Hugging Face repository for the current inference implementation, model configuration, and supported request format.

## Future Improvements

- Improve detection performance on complex PCB layouts
- Add batch PCB image inspection
- Export inspection reports
- Add defect severity classification
- Integrate manufacturing inspection workflows
- Improve model evaluation and confidence calibration
- Add historical inspection analytics

## Limitations

- Detection performance depends on image quality and model training data.
- Small or overlapping defects may be difficult to detect.
- High confidence does not guarantee that every defect has been detected.
- The model comparison dashboard represents predictions for the submitted image, not necessarily a formal test-set benchmark.
- Production use requires validation on representative manufacturing PCB images.

## Author

**Pravin Patil**

Computer Engineering | AI & Machine Learning | Computer Vision

- Portfolio: [pravinpatil.netlify.app](https://pravinpatil.netlify.app/)
- GitHub: [PravinPatil07](https://github.com/PravinPatil07)
- Hugging Face: [PravinPatil007](https://huggingface.co/PravinPatil007)

---

<p align="center">
  <b>PCBVision AI — Intelligent PCB Inspection Through Computer Vision</b>
</p>
