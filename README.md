# Deep Learning for Environmental Sustainability: Waste Object Detection and Segmentation

Semester project for CS4045 (Deep Learning for Perception) — Part 1 focuses on detecting and segmenting waste using the TACO dataset with YOLOv8 (object detection) and a custom U-Net (semantic segmentation). The dataset is filtered to the 5 most frequent classes to address imbalance and keep training tractable.

## Quick Links
- Notebook: [TACO_Waste_Detection_Segmentation.ipynb](TACO_Waste_Detection_Segmentation.ipynb)
- Report (PDF): [ TACO_Waste_Detection_Segmentation_Report.pdf](TACO_Waste_Detection_Segmentation_Report.pdf)
- Weights: [Weights/](Weights/)

## Abstract
We use the TACO dataset to build two complementary models: YOLOv8-Nano for object-level detection and a scratch-built U-Net for pixel-wise segmentation. The dataset is restricted to the top-5 frequent categories (Cigarette, Unlabeled litter, Plastic film, Clear plastic bottle, Other plastic) to mitigate severe class imbalance. Augmentations (flips, rotations, color jitter) improve generalization on the ~861-image subset. Final metrics: YOLOv8-N achieves Precision 0.248 and mAP@50 0.194; the custom U-Net reaches mean IoU 0.2259. The project contrasts object- vs pixel-level waste identification and discusses sustainability implications.

## Project Structure
- [TACO_Waste_Detection_Segmentation.ipynb](TACO_Waste_Detection_Segmentation.ipynb): EDA, preprocessing, training, evaluation, and inference cells for YOLOv8 and U-Net.
- [Weights/](Weights/): Model checkpoints (YOLO and U-Net).
- [TACO_Waste_Detection_Segmentation_Report.pdf](TACO_Waste_Detection_Segmentation_Report.pdf): LaTeX-compiled report.

## Dataset
- Source: TACO (Trash Annotations in Context): https://www.kaggle.com/datasets/kneroma/tacotrashdataset
- Format: COCO annotations with bounding boxes and polygons.
- Filter: Keep only top-5 classes by frequency (IDs 0–4 in this project). Remove other class annotations and drop images without remaining labels.
- Split: Train/val as configured in the notebook (reproducible split with fixed seed).

## Setup
1) Create and activate a Python environment (>=3.10).
2) Install dependencies (typical stack):
```
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu121
pip install ultralytics albumentations opencv-python matplotlib seaborn pandas pycocotools tqdm
```
3) Place the TACO dataset under a data/ folder (or update paths in the notebook):
```
./data/taco/
    images/
    annotations.json
```

## Reproducibility
- Seeds fixed in the notebook (Python, NumPy, PyTorch, and dataloader workers) for ±1% metric reproducibility.
- All hyperparameters, paths, and transforms are documented in the notebook cells.

## Workflow
1) Run EDA: class counts, object density, sample images and masks.
2) Filter to top-5 classes: prune annotations and keep images with remaining labels.
3) Apply augmentations (Albumentations): horizontal/vertical flips, random rotation, color jitter.
4) Train YOLOv8-N (or -S): monitor Precision, Recall, mAP@50, mAP@50-95.
5) Train custom U-Net: monitor IoU and Dice; overlay predicted masks for qualitative checks.
6) Compare detection vs segmentation: discuss class imbalance, overlaps, and noise.

## Key Results
- YOLOv8-N (top-5 classes): Precision 0.248, mAP@50 0.194, mAP@50-95 reported in notebook.
- Custom U-Net: mean IoU 0.2259 (Dice score reported in notebook), qualitative overlays provided.

## Run Tips
- Start with the notebook cells in order; paths are parameterized near the top.
- Use mixed precision (AMP) if available to speed up training.
- If GPU memory is limited, reduce input size or batch size; keep augmentations enabled.

## Citation
If you use this work or extend it, please cite the TACO dataset and acknowledge the course project context (CS4045, Dr. Ahmad Raza Shahid).