# Rice Field Weed Classification

A PyTorch-based multi-class image-classification project for identifying 11 weed species found in rice fields in Bangladesh. The notebook compares a custom CNN with four ImageNet-pretrained transfer-learning architectures and includes model-interpretability experiments.

> **Research note:** The metrics below are the values recorded in the uploaded notebook. They should be treated as preliminary results, not as a leakage-free benchmark. The notebook oversamples minority classes before splitting the balanced dataset into train/validation/test subsets. This can place duplicated copies of the same original image in different subsets and inflate test performance. See [Evaluation caveat](#evaluation-caveat) before citing the scores.

## Project highlights

- 11-class RGB image classification with PyTorch and `torchvision`
- Image resizing, random resized cropping, horizontal flipping and normalization
- Class balancing by downsampling/oversampling to 300 images per class
- Custom CNN baseline
- Transfer learning: ResNet50, MobileNetV2, EfficientNet-B3 and DenseNet201
- Adam optimizer, cross-entropy loss, mixed-precision training and early stopping
- Explainability experiments using Grad-CAM, Grad-CAM++, Eigen-CAM and LIME

## Dataset

The project uses **A comprehensive dataset of rice field weed detection from Bangladesh**, Mendeley Data, Version 4.

- Dataset: https://data.mendeley.com/datasets/mt72bmxz73/4
- DOI: [10.17632/mt72bmxz73.4](https://doi.org/10.17632/mt72bmxz73.4)
- Published dataset description: 3,632 RGB `.jpg` images across 11 classes
- Collection locations: rice fields in Narsingdi and Munshiganj, Bangladesh
- Dataset licence: CC BY 4.0

### Weed classes

The published dataset description lists these species:

1. *Alternanthera philoxeroides*
2. *Centella asiatica*
3. *Commelina benghalensis*
4. *Cyperus ochraceus*
5. *Fimbristylis littoralis*
6. *Ipomoea aquatica* (the source dataset text uses the spelling “Ipomoea aquatic”)
7. *Marsilea minuta*
8. *Panicum repens*
9. *Paspalum scrobiculatum*
10. *Pteris vittata*
11. *Synedrella nodiflora*

The dataset folder names are expected to be class subdirectories, compatible with `torchvision.datasets.ImageFolder`.

## Repository structure

```text
rice-field-weed-classification/
├── README.md
├── rice_field_weed_classification.ipynb
├── requirements.txt
├── .gitignore
├── CITATION.cff
└── LICENSE
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/<YOUR-USERNAME>/rice-field-weed-classification.git
cd rice-field-weed-classification
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
```

Activate it, then run:

```bash
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your CUDA setup by following the official PyTorch installation selector: https://pytorch.org/get-started/locally/.

### 3. Download and arrange the dataset

Download Version 4 from Mendeley Data:

https://data.mendeley.com/datasets/mt72bmxz73/4

Extract the archive so the image folders are arranged like this:

```text
dataset/
└── Rice Field weed BD Dataset_V4/
    ├── W_CL_01_Alternanthera philoxeroides/
    ├── W_CL_02_Centella asiatica/
    ├── ...
    └── W_CL_11_Synedrella nodiflora/
```

Folder names may vary slightly depending on the archive. Each class folder should contain its corresponding images.

### 4. Configure the dataset path

The uploaded notebook was authored in Kaggle and currently references:

```python
"/kaggle/input/rfwbd366/Rice Field weed BD Dataset_V4"
```

Update `base_path` / `input_dir` to the extracted dataset directory in your environment. The notebook also writes the balanced dataset to `/kaggle/working/rfwbd_balanced`; change `output_dir` and `data_dir` if running outside Kaggle.

### 5. Run the notebook

Open `rice_field_weed_classification.ipynb` in Jupyter or Kaggle. The original notebook uses CUDA directly (`.to('cuda')`), so a CUDA-enabled runtime is required unless those device references are changed to a CPU/GPU device variable.

## Recorded results

The following are transcribed from the saved notebook outputs. Precision, recall and F1 are weighted averages.

| Model | Test accuracy | Weighted precision | Weighted recall | Weighted F1 |
|---|---:|---:|---:|---:|
| Custom CNN | 97.78% | 0.9780 | 0.9778 | 0.9777 |
| ResNet50 | 92.12% | 0.9268 | 0.9212 | 0.9207 |
| MobileNetV2 | 96.06% | 0.9635 | 0.9606 | 0.9595 |
| EfficientNet-B3 | 96.06% | 0.9637 | 0.9606 | 0.9605 |
| DenseNet201 | **98.18%** | **0.9826** | **0.9818** | **0.9814** |

DenseNet201 has the highest recorded test accuracy in the notebook. These scores are reported as-is and have not been independently reproduced in this repository.

## Evaluation caveat

The notebook balances the full dataset first by copying minority-class images until each class has 300 samples, and only then applies a random 70% / 20% / 10% split. As a result, duplicate copies of an original image can occur in more than one split. This creates data leakage and means the reported test scores may be optimistic.

For a defensible evaluation:

1. Split the original, unbalanced dataset into train/validation/test sets first.
2. Apply oversampling or class-weighted loss to the training set only.
3. Keep validation and test sets untouched and free of duplicate source images.
4. Use a fixed random seed and, where possible, group near-duplicate photographs so related images cannot cross splits.
5. Retrain and report the new test metrics separately from the historical notebook results.

## Explainable AI

The notebook includes Grad-CAM, Grad-CAM++, Eigen-CAM and LIME visualizations. Note that the saved XAI code explicitly reloads the **ResNet50** checkpoint, even though DenseNet201 has the best recorded classification score. The visual explanations therefore correspond to ResNet50, not automatically to the best-performing model.

## Reproducibility and implementation notes

- Input size: 224 × 224
- Batch size: 32
- Train/validation/test split in the balanced-data workflow: 70% / 20% / 10%
- Optimizer: Adam, learning rate 0.001
- Loss: cross-entropy
- Maximum epochs: 50
- Early stopping patience: 5
- Mixed precision: CUDA AMP

These settings describe the notebook implementation. Results can vary because the notebook does not set a global random seed.

## Citation

If you use the dataset, cite the dataset record:

Ali, M. S., Rashid, M. R. A., Hossain Orpa, T., Kabir, M. A., Kamrul, M., Bhuiyan Aumy, S. H., Mridha, M. H., Sajeeb, I. H., Islam, M. M., & Jabid, T. (2024). *A comprehensive dataset of rice field weed detection from Bangladesh* (Version 4). Mendeley Data. https://doi.org/10.17632/mt72bmxz73.4

## Licence

The dataset is distributed under **CC BY 4.0** by its authors. This repository's `LICENSE` applies to the project code and documentation only; it does not replace or modify the dataset's licence. Retain the dataset attribution when redistributing or using the data.
