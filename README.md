# Cats vs Dogs — Transfer Learning (EfficientNetB0 / ResNet50V2 / VGG16)

Binary cat/dog classification on Oxford-IIIT Pet using three ImageNet-pretrained backbones.
The notebooks explore class weighting, dropout, fine-tuning depth, label smoothing and
learning-rate schedules.

## Results

| Backbone | Best accuracy | Cats F1 | Dogs F1 |
|---|---|---|---|
| EfficientNetB0 | 89% | 0.83 | 0.92 |
| ResNet50V2 | **90%** | 0.84 | 0.93 |
| VGG16 | **90%** | 0.85 | 0.93 |

ResNet50V2 and VGG16 both reach 90% with class weighting / label smoothing, while
EfficientNetB0 plateaus around 89%.

## Contents

| Path | Description |
|---|---|
| `notebooks/EfficientNetB0 Transfer Learning.ipynb` | EfficientNetB0 experiments (3 phases) |
| `notebooks/ResNet50V2 Transfer Learning.ipynb` | ResNet50V2 experiments (4 phases) |
| `notebooks/VGG16 Transfer Learning.ipynb` | VGG16 experiments (2 phases) |
| `reports/Transfer Learning_ EfficientNetB0 Pretrained Architecture (1).pdf` | EfficientNetB0 report |
| `reports/Transfer Learning_ ResNet50V2 Pretrained Architecture (1).pdf` | ResNet50V2 report |
| `reports/Transfer Learning_ VGG16 Pretrained Architecture (1).pdf` | VGG16 report |

## Approach

* Data resized to 224x224 and scaled with each backbone's `preprocess_input`.
* Two-phase training: frozen-base warm-up for the new classifier head, then selective
  fine-tuning with a low learning rate.
* Experiments vary class weights, dropout, number of unfrozen layers and label smoothing to
  fix the cat/dog imbalance (the dataset is roughly two-thirds dogs).

## Running

The notebooks use TensorFlow Datasets (`oxford_iiit_pet`) and install their own dependencies
in the first cells. A GPU runtime is recommended.
