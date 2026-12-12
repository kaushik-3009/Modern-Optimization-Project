# Optimizing LoRA Fine-Tuning for Skin Lesion Classification Using Vision Transformers

**Course:** CS 594 – Modern Optimization for Data Analysis  
**University:** University of Illinois Chicago

## Project Overview

This project investigates parameter-efficient fine-tuning of Vision Transformers for skin lesion classification using Low-Rank Adaptation (LoRA). The objective is to evaluate how different optimization algorithms, hyperparameter configurations, loss functions, and regularization techniques affect classification performance and parameter efficiency.

We use a pretrained DeiT-Tiny model and apply LoRA to the query and value projections of its attention layers while keeping the pretrained backbone frozen.

## Dataset

The project uses the DermaMNIST+ dataset with images of size 224 × 224.

| Dataset Split | Number of Images |
| ------------- | ---------------: |
| Training      |            7,007 |
| Validation    |            1,003 |
| Testing       |            2,005 |
| Total         |           10,015 |

The dataset contains seven skin lesion categories:

- Actinic keratoses (AKIEC)
- Basal cell carcinoma (BCC)
- Benign keratosis-like lesions (BKL)
- Dermatofibroma (DF)
- Melanoma (MEL)
- Melanocytic nevi (NV)
- Vascular lesions (VASC)

Class imbalance is addressed using weighted cross-entropy.

## Model Architecture

- Pretrained model: `facebook/deit-tiny-patch16-224`
- Frozen pretrained backbone
- LoRA adapters applied to query and value projections
- Trainable seven-class classification head
- LoRA ranks evaluated: 2, 4, 8 and 16

## Optimization Methods

The project investigates the following optimization techniques:

- AdamW
- SGD with momentum
- Weighted and unweighted cross-entropy
- L2 regularization
- Group Lasso regularization
- Subgradient SGD
- Proximal SGD
- Constant and decaying learning rate schedules

## Repository Structure

```text
Modern-Optimization-Project/
├── README.md
├── requirements.txt
├── baseline.ipynb
├── CS594_LoRA_Skin_Lesion.ipynb
└── updated_proposal.pdf
```

- `baseline.ipynb`: Initial baseline implementation and preliminary experiments.
- `CS594_LoRA_Skin_Lesion.ipynb`: Complete implementation, hyperparameter optimization, regularization experiments, final training and test evaluation.
- `updated_proposal.pdf`: Initial project objectives and proposed methodology.
- `requirements.txt`: Python dependencies required to execute the notebooks.

## Installation

Clone the repository:

```bash
git clone https://github.com/kaushik-3009/Modern-Optimization-Project.git
cd Modern-Optimization-Project
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The project can also be executed directly using Google Colab.

## Execution Instructions

1. Open `CS594_LoRA_Skin_Lesion.ipynb` in Google Colab.
2. Navigate to Runtime → Change runtime type and select a GPU.
3. Install the required dependencies.
4. Execute the notebook cells sequentially.

The notebook follows the experimental workflow described below.

### Step 1: Environment Setup

Configure the GPU environment and install the required Python libraries.

### Step 2: Dataset Preparation

Load the training, validation and test datasets, verify dataset integrity, analyze class distribution, and calculate class weights.

### Step 3: Data Preprocessing

Apply image transformations, training data augmentation, normalization and DataLoader configuration.

### Step 4: Model Implementation

Load the pretrained DeiT-Tiny model, freeze the backbone, and implement LoRA adapters.

### Step 5: Baseline Experiments

Train and evaluate the linear probing baseline and standard LoRA configuration.

### Step 6: Hyperparameter Optimization

Compare optimizers, learning rates, LoRA ranks and class-weighting strategies using validation macro-F1.

### Step 7: Regularization Experiments

Evaluate L2 regularization, Group Lasso, subgradient SGD, proximal SGD and learning rate schedules.

### Step 8: Final Model Training

Train the seven selected model configurations using early stopping based on validation macro-F1.

### Step 9: Final Test Evaluation

Evaluate the trained models on the held-out test dataset and generate classification metrics, confusion matrices, learning curves, per-class recall and sparsity analysis.

## Final Model Configurations

| Model              | Rank | Optimizer       | Regularization |
| ------------------ | ---: | --------------- | -------------- |
| Linear Probe       |    — | AdamW           | Weight Decay   |
| Standard LoRA      |    4 | AdamW           | Weight Decay   |
| Optimized LoRA     |    8 | AdamW           | None           |
| Unregularized LoRA |    8 | SGD             | None           |
| L2 LoRA            |    8 | SGD             | L2             |
| Subgradient LoRA   |    8 | Subgradient SGD | Group Lasso    |
| Proximal LoRA      |    8 | Proximal SGD    | Group Lasso    |

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Macro-F1 score
- Balanced accuracy
- Macro AUROC
- Per-class recall
- Confusion matrices
- Trainable parameter count
- Active and inactive LoRA components
- Numerical effective rank

## Experimental Results

| Model              | Macro-F1 | Balanced Accuracy | Macro AUROC |
| ------------------ | -------: | ----------------: | ----------: |
| Linear Probe       |    0.208 |             0.207 |       0.793 |
| Standard LoRA      |    0.508 |             0.499 |       0.924 |
| Optimized LoRA     |    0.456 |             0.557 |       0.902 |
| Unregularized LoRA |    0.203 |             0.304 |       0.750 |
| L2 LoRA            |    0.201 |             0.298 |       0.749 |
| Subgradient LoRA   |    0.201 |             0.297 |       0.750 |
| Proximal LoRA      |    0.201 |             0.297 |       0.750 |

## Key Findings

- AdamW achieved better validation performance than the tested SGD configurations.
- Rank-8 LoRA achieved the highest validation macro-F1 during rank selection.
- Weighted cross-entropy improved balanced accuracy and recall for certain minority classes.
- Standard LoRA achieved the highest final test macro-F1 and macro AUROC.
- Optimized LoRA achieved the highest final balanced accuracy.
- Group Lasso did not produce meaningful additional sparsity at the selected regularization strength.
- Excessively strong regularization eliminated all LoRA rank components in the proximal pilot experiment.

## Limitations and Future Work

- Experiments were conducted using a single random seed.
- Hyperparameter exploration was limited by computational resources.
- Physical pruning and inference acceleration were not demonstrated.
- Future work includes broader hyperparameter optimization, multiple random seeds, adaptive proximal optimization and further investigation of structured sparsity.

## Technologies Used

- Python
- PyTorch
- Torchvision
- Hugging Face Transformers
- MedMNIST
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- CUDA

## Team Members

- Gauthami Ghadiyaram
- Kaushik Sanjay Prabhakar
- Jinhong Bai

## References

1. Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, ICLR, 2022.
2. Touvron et al., Training Data-Efficient Image Transformers and Distillation Through Attention, ICML, 2021.
3. Yang et al., MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification, Scientific Data, 2023.
4. Parikh and Boyd, Proximal Algorithms, Foundations and Trends in Optimization, 2014.
5. Yuan and Lin, Model Selection and Estimation in Regression with Grouped Variables, 2006.
6. Loshchilov and Hutter, Decoupled Weight Decay Regularization, ICLR, 2019.
