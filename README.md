# ML4SCI Test 2h — Vision Transformer on Rotated MNIST

## 📌 Overview
This notebook implements a deep learning pipeline for image classification using a **Vision Transformer (ViT)**-style architecture on the **Rotated MNIST dataset**.

The goal is to evaluate how well transformer-based models handle **geometric transformations (rotations)** in images.

---

## 🎯 Objectives
- Learn rotation-invariant representations
- Compare model robustness under transformed inputs
- Analyze performance using standard classification metrics

---

## 🧠 Methodology

### 1. Dataset
- Base dataset: MNIST (handwritten digits)
- Augmentation: Random rotations applied to images
- Input shape: `(1, 28, 28)`

---

### 2. Data Preprocessing
- Normalization of pixel values
- Random rotation transformations
- Conversion to PyTorch tensors

---

### 3. Model Architecture

#### Vision Transformer (ViT)-Inspired Design
- Patch extraction from images
- Linear embedding of patches
- Positional encoding
- Transformer encoder blocks:
  - Multi-head self-attention
  - Feed-forward layers
- Classification head

---

### 4. Training Pipeline
- Loss Function: CrossEntropyLoss
- Optimizer: Adam
- Training strategy:
  - Mini-batch gradient descent
  - GPU acceleration (if available)

---

### 5. Evaluation Metrics
- Accuracy
- Loss curves (training vs validation)
- Visual inspection of predictions

---

## 📊 Experiments

### Rotation Robustness
- Model tested on rotated digits
- Observes degradation/improvement in classification

---

## ⚙️ Additional Features

### Model Complexity
- FLOPs (Floating Point Operations) computed
- Helps estimate computational cost

### Pruning
- Kernel pruning applied to reduce model size
- Evaluates trade-off:
  - Accuracy vs Efficiency

### Sparsity Analysis
- Measures percentage of zero weights after pruning

---

## 📦 Outputs
- Trained model weights (`.pth`)
- Loss plots
- Accuracy metrics
- Pruned model evaluation

---

## 🚀 Key Insights
- Transformers can learn spatial relationships but may require more data than CNNs
- Rotation augmentation significantly improves generalization
- Pruning reduces model size with minor performance drop

---

## 🛠 Requirements
- Python 3.8+
- PyTorch
- torchvision
- matplotlib
- tqdm

---

## 📌 Future Work
- Compare with CNN baselines
- Use larger datasets (e.g., CIFAR, ImageNet)
- Explore advanced positional encodings

---