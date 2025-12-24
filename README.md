# Gender Classification and Detection Project

## Overview
This project implements a comprehensive gender classification and detection system using deep learning techniques. It combines YOLO object detection for face localization with EfficientNet-based classification for gender prediction.

## Project Structure
```
├── classifier.ipynb          # EfficientNet-based gender classification model
├── yolo+pipeline.ipynb       # YOLO object detection and complete pipeline
├── report.pdf                # Project documentation and results
├── Roboflow.png             # Project assets
└── README.md                # This file
```

## Features

### 1. Gender Classification (classifier.ipynb)
- **Model**: EfficientNet V2 Large pre-trained model
- **Face Detection**: MTCNN (Multi-task Cascaded Convolutional Networks) for face cropping
- **Data Preprocessing**: 
  - Face cropping and alignment using MTCNN
  - Image resizing to 224×224 pixels
  - Advanced data augmentation using Albumentations
- **Training Features**:
  - Transfer learning with fine-tuning
  - Custom dataset handling with PyTorch
  - Label encoding for multi-class classification
  - Model checkpointing and evaluation

### 2. YOLO Detection Pipeline (yolo+pipeline.ipynb)
- **Model**: YOLOv11 nano for real-time face detection
- **Training Configuration**:
  - 100 epochs
  - Image size: 640×640
  - Batch size: 16
  - Learning rate: 0.01
- **Classes**: Male and Female detection
- **Dataset**: Custom YAML configuration for training and validation

## Requirements

### Python Libraries
```bash
pip install torch torchvision
pip install ultralytics
pip install mtcnn opencv-python
pip install albumentations
pip install pandas numpy pillow
pip install scikit-learn tqdm
```

### Hardware Requirements
- GPU recommended for training (CUDA-compatible)
- Sufficient RAM for dataset loading
- Storage for model checkpoints

## Installation

1. Clone this repository:
```bash
git clone https://github.com/umairinayat/gender-classification-yolo-efficientnet.git
cd gender-classification-yolo-efficientnet
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Gender Classification
1. Open `classifier.ipynb` in Jupyter Notebook or VS Code
2. Configure dataset paths:
   - Set `ROOT_DATASET_DIR` to your training data directory
   - Organize data in folders named by class labels (e.g., '0', '14', '-1')
3. Run cells sequentially to:
   - Load and preprocess data with face detection
   - Train the EfficientNet model
   - Evaluate model performance
   - Save trained model checkpoints

### YOLO Detection Pipeline
1. Open `yolo+pipeline.ipynb`
2. Configure dataset:
   - Update paths in the YAML configuration
   - Ensure train/valid split is properly organized
3. Run training pipeline:
   - Model will train on face detection
   - Results and checkpoints saved automatically
4. Run inference on test images

## Dataset Structure

### For Classifier
```
Train/
├── 0/           # Class 0 images
├── 14/          # Class 14 images
└── -1/          # Class -1 images
```

### For YOLO
```
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── data.yaml
```

## Model Architecture

### EfficientNet V2 Large
- Pre-trained on ImageNet
- Fine-tuned for gender classification
- Input size: 224×224×3
- Output: Multi-class prediction

### YOLOv11
- Real-time object detection
- Optimized for face localization
- Binary classification: male/female

## Data Augmentation
The classifier uses Albumentations library for:
- Random rotations
- Horizontal flips
- Color jittering
- Normalization
- PyTorch tensor conversion

## Training Process
1. **Face Detection**: MTCNN extracts faces from raw images
2. **Preprocessing**: Faces resized and augmented
3. **Model Training**: Transfer learning with frozen/unfrozen layers
4. **Validation**: Regular evaluation on validation set
5. **Testing**: Final model evaluation on test set

## Results
Detailed results and performance metrics can be found in [report.pdf](report.pdf).

## Future Improvements
- [ ] Implement age classification
- [ ] Add real-time video processing
- [ ] Improve model ensemble techniques
- [ ] Deploy as web service
- [ ] Add data visualization dashboard

## Acknowledgments
- Ultralytics for YOLO implementation
- PyTorch team for deep learning framework
- MTCNN for face detection
- Roboflow for dataset management

## License
This project is available for educational purposes.

## Author
Student ID: Umair Inayat

## Contact
For questions or collaboration, please open an issue in this repository.

---
**Note**: Make sure to update dataset paths and configuration parameters according to your local setup before running the notebooks.
