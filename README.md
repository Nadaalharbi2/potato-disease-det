
# AI-Based Potato Leaf Disease Detection and Visible Damage Assessment

### YOLOv8n and HSV-Based Research Prototype

**University of Hail**  
College of Computer Science and Engineering  
Executive Master in Artificial Intelligence

**Researcher:** Nada Yahya S. Alhelali  
**Supervisor:** Dr. Meshari Alazmi

---

## 1. Project Overview

This research investigates an artificial intelligence framework for potato leaf disease screening and visible damage severity assessment.

The proposed system integrates:

- **YOLOv8n** for detecting and classifying potato leaves.
- **HSV Color Segmentation** for estimating visible tissue discoloration.
- **Streamlit** for interactive image analysis and visualization.

The framework is intended to support preliminary agricultural screening rather than confirmed pathogen diagnosis.

**Live Prototype:**  
https://potato-disease-de.streamlit.app

## 2. Research Objectives

1. Develop a binary potato leaf detection framework.
2. Evaluate the performance of YOLOv8n.
3. Investigate HSV-based visible damage estimation.
4. Improve leaf-region isolation to reduce background interference.
5. Assess segmentation agreement, estimation error, and robustness.
6. Explore generalization to independent agricultural imagery.

## 3. Dataset

The research uses a customized potato disease dataset obtained from Kaggle.

**Source:**  
https://www.kaggle.com/datasets/mirmarufahmed/potato-disease-dataset

The dataset includes five retained source categories:

| Original Category | Binary Label |
|---|---|
| Healthy | Healthy |
| Early Blight | Infection |
| Late Blight | Infection |
| Fungi | Infection |
| Pest | Infection |

The Virus category was excluded.

### Dataset Preparation

- Selected source images: 4,748
- Exact duplicates removed: 19
- Retained images: 4,729

The current Colab dataset is organized as follows:

| Split | Images |
|---|---:|
| Training | 3,317 |
| Validation | 468 |
| Testing | 944 |
| Total | 4,729 |

SHA-256 inspection found no byte-identical duplicates in these partitions.

However, near-duplicate and source-overlap checks remain necessary.

The officially submitted research proposal documents a different partition configuration. Experimental results must therefore be associated with the exact dataset version used.

## 4. Model Architecture

### YOLOv8n Detection

The current trained model uses two operational classes:

- Class 0: Healthy
- Class 1: Infection

The detection model learns visual features from annotated images and does not use image filenames as prediction inputs.

Its output includes:

- Predicted class
- Detection confidence
- Bounding box coordinates

A bounding box does not represent the exact anatomical boundary of a leaf.

### HSV-Based Damage Estimation

The preliminary implementation uses HSV color thresholds to identify candidate discoloration.

Its initial full-image color measurement may be affected by:

- Background pixels
- Illumination variation
- Shadows
- Natural leaf discoloration
- Incorrect leaf-area estimation

A planned refinement will constrain damage estimation to a validated whole-leaf region.

## 5. Preliminary Research Results

The officially submitted research proposal reports the following preliminary YOLOv8n detection results:

| Metric | Reported Value |
|---|---:|
| Precision | 98.48% |
| Recall | 98.67% |
| mAP@50 | 99.40% |
| mAP@50–95 | 99.40% |

These are preliminary detection metrics, not independently validated field-deployment performance.

### Preliminary HSV Evaluation

An initial comparison using one manually annotated image reported:

| Metric | Value |
|---|---:|
| IoU | 46.61% |
| Dice | 63.58% |
| Estimated Damage | 3.96% |
| Reference Damage | 3.41% |
| Absolute Difference | 0.55 percentage points |

Further independent annotation and multi-image evaluation are required.

## 6. Known Limitations

The current research prototype has several limitations:

1. Some visibly affected leaves may be classified as Healthy.
2. Detection confidence does not establish diagnostic certainty.
3. The preliminary HSV method may include background pixels.
4. Fixed color thresholds are sensitive to imaging conditions.
5. The Infection class includes multiple disease and pest-damage categories.
6. Field generalization has not been established.
7. Provisional severity tiers are not validated agronomic thresholds.

## 7. Planned Improvements

The next experimental stages include:

- Label and annotation quality assessment
- Near-duplicate and dataset-leakage investigation
- Analysis of false-negative detections
- Improved YOLOv8n training and validation
- Leaf segmentation using SAM or an alternative approach
- Leaf-constrained HSV damage estimation
- Evaluation using reference segmentation masks
- Comparison with YOLO11 after establishing a reliable YOLOv8n baseline

Planned features must not be interpreted as completed or experimentally validated.

## 8. Streamlit Application

The repository contains a Streamlit interface for uploading potato leaf images and displaying model predictions.

The application uses the model checkpoint:

`best.pt`

The currently published application code should be reviewed for confidence handling and HSV calculation limitations.

### Main Repository Files

| File | Description |
|---|---|
| app.py | Streamlit application |
| best.pt | YOLO model checkpoint |
| requirements.txt | Python dependencies |
| packages.txt | System dependency configuration |
| README.md | Project documentation |

## 9. Local Installation

Clone the repository:

    git clone https://github.com/Nadaalharbi2/potato-disease-det.git

Enter the project directory:

    cd potato-disease-det

Install the required packages:

    pip install -r requirements.txt

Run the application:

    streamlit run app.py

Ensure that `best.pt` corresponds to the intended trained model version.

## 10. Research Ethics and Scope

This project is an experimental academic research prototype.

Its outputs are image-derived estimates and must not be interpreted as confirmed plant pathology diagnoses.

The provisional severity categories are not established agronomic intervention thresholds.

Any agricultural treatment decision requires appropriate professional assessment and field validation.

External images, including potential NADEC research data, may only be used subject to applicable authorization.

## 11. Research Context

This repository supports the research proposal:

**An Artificial Intelligence Framework for Potato Leaf Disease Detection and Visible Damage Severity Assessment**

University of Hail  
Executive Master in Artificial Intelligence

The research focuses on binary screening and quantitative visible-damage assessment. Genetic resistance prediction, yield optimization, and treatment optimization are outside the scope of this specific research proposal.

---

**Research Status:** Preliminary prototype and ongoing experimental validation.
