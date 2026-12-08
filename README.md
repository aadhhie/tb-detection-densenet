# 🫁 Reliable Tuberculosis Detection & Visual Explainability System

An end-to-end automated clinical triage web application that detects pulmonary tuberculosis (TB) from Chest X-Ray (CXR) radiographs using **DenseNet-121**, **CLAHE contrast enhancement**, and **Grad-CAM** visual explainability.

---

## 📌 Project Overview

Early screening of Tuberculosis via chest radiography is critical, yet manual interpretation can be challenging due to subtle early-stage pulmonary manifestations. This system combines deep convolutional feature extraction with medical image preprocessing and Explainable AI (XAI) to provide both a probability assessment and visual proof of the regions influencing the model's decision.

### Key Features
* **Medical Image Enhancement (CLAHE):** Uses Contrast Limited Adaptive Histogram Equalization to sharpen low-contrast lung tissues and reveal subtle opacities or cavitary lesions.
* **Deep Learning Backbone:** Leverages transfer learning via a customized **DenseNet-121** architecture fine-tuned for binary diagnostic triage (`Normal` vs. `Tuberculosis`).
* **Visual Explainability (Grad-CAM):** Generates real-time activation heatmaps over the final dense block layers (`denseblock4`), allowing clinicians and reviewers to verify whether the AI is focusing on genuine pathological lung regions.
* **3-Stage Inspection Triad:** Interactive web interface displaying the CLAHE-enhanced scan, raw activation map, and adjustable-opacity heatmap overlay side by side.

---

## 🛠️ Tech Stack

* **Deep Learning:** PyTorch, Torchvision (`DenseNet-121`)
* **Explainable AI:** `pytorch-grad-cam`
* **Computer Vision:** OpenCV (`opencv-python-headless`), Pillow, NumPy
* **Frontend & Deployment:** Streamlit Community Cloud

---

## 📊 Dataset & Preprocessing Pipeline

The pipeline is built around standard Posterior-Anterior (PA) **Chest Radiograph (CXR)** public benchmarks (such as the *Shenzhen Hospital / Montgomery County CXR Sets*):
1. **Spatial Resizing:** Standardizes input radiographs to `256 × 256` pixels.
2. **CLAHE Filtering:** Converts images to grayscale and applies adaptive histogram equalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`).
3. **Channel Normalization:** Normalizes pixel distributions using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

---

## 🚀 Running Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/aadhhie/tb-detection-densenet.git](https://github.com/aadhhie/tb-detection-densenet.git)
   cd tb-detection-densenet
