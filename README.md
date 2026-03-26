# ML4SCI GSoC 2026 
## Specific Task 2h: Linear attention vision transformers for end to end mass regression and classification

### Task Description
* **Objective:** Train a linear-scale attention vision transformer.
* **Goal:** Finetune the model for classification using a low learning rate on the provided labelled dataset and compare the results with a model trained from scratch. Include a regression head.
* **Evaluation:** Train the finetuned and scratch models on 80% of the labelled data and evaluate them on the remaining 20%. Ensure no overfitting occurs on the test dataset. Provide a Jupyter notebook documenting the solution, along with the model weights.
* **Datasets:** Unlabelled (Pretraining Stage) and Labelled (Finetuning Stage).

---

### Solution Overview
This repository contains the full end-to-end solution for Task 2h. To overcome the quadratic computational complexity of conventional self-attention on continuous jet images, two highly efficient, linear-complexity vision transformers are leveraged:
1. **L2ViT** (Lightweight Vision Transformer)
2. **XCiT** (Cross-Covariance Image Transformers)

These models effectively construct robust representations of the underlying data and are equipped with a dual-head architecture to perform both mass regression and signal/background classification simultaneously.

### Methodology
1. **Self-Supervised Pretraining:** Utilizing the Unlabelled dataset, the transformer backbones are pretrained through a reconstruction task using an Autoencoder-style architecture. This allows the models to learn universal, physics-aware structural symmetries from the data without explicit labels.
2. **Baseline (Training from Scratch):** The L2ViT and XCiT architectures (equipped with classification and regression heads) are trained entirely from scratch, utilizing an 80/20 train-test split of the Labelled dataset.
3. **Finetuning:** The backbones are initialized with the pretrained weights and precisely finetuned on the 80/20 labeled split using a lower learning rate.
4. **Evaluation:** Both the scratch and finetuned pipelines are evaluated on the 20% hold-out set, with classification performance measured by Accuracy and mass regression performance measured by Normalized Mean Squared Error (MSE). `torch.cuda.amp` (Mixed Precision) is utilized throughout to handle memory-intensive vision transformers rapidly.

### Files & Directory Structure
- `ML4SCI_Test_2h.ipynb`: The comprehensive Jupyter Notebook containing the full pipeline—data exploration and pre-processing, custom PyTorch Dataset implementations, model architecture definitions, the execution of all training experiments, and final performance inferencing. Highly detailed markdown explanations accompany each section.
- `models/`: This directory contains the saved PyTorch state dictionary model weights generated during the notebook's execution, fulfilling the task sub-requirement. It includes:
  - `l2vit_scratch.pth`, `l2vit_pretrained_backbone.pth`, `l2vit_finetuned.pth`
  - `xcit_scratch.pth`, `xcit_pretrained_backbone.pth`, `xcit_finetuned.pth`

### Results Conclusion
As documented within the Jupyter Notebook, **the finetuned models consistently outperform their from-scratch counterparts**. Pretraining allows the models to extract richer feature embeddings, ultimately leading to tighter discrimination between signals and background (yielding higher accuracy) and more precise mass predictions (yielding lower MSE). Both L2ViT and XCiT generalize effectively to the independent 20% validation split without showing signs of severe overfitting.

---

**Mentors:**
Diptarko Choudhury (NISER) | Sergei Gleyzer (University of Alabama) | Ruchi Chudasama (University of Alabama) | Shravan Chaudhari (New York University) | Purva Chaudhari (Vishwakarma Institute of Technology)

*Submitted as part of the GSoC 2026 ML4SCI candidate evaluation.*