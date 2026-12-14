# Plant Leaf Disease Classification (PyTorch)

Image classification on the PlantVillage dataset (39 classes): a custom CNN baseline compared with ResNet18 trained from scratch and fine-tuned from ImageNet weights, plus a Gradio demo.

| ![Demo 1](assets/demo1.png) | ![Demo 2](assets/demo2.png) | ![Demo 3](assets/demo3.png) |![Demo 4](assets/demo4.png) | ![Demo 5](assets/demo5.png)
|:---:|:---:|:---:|:---:|:---:|
| Background without leaves image | Blueberry healthy image | Corn healthy image | Tomato early blight image | Paederia foetida (not included in classes)|

## Results

All models are evaluated on the same held-out test set (8,318 images, stratified split, seed 42).

| Model | Input | Parameters | Test accuracy | Macro F1 | Misclassified |
|---|---|---|---|---|---|
| Baseline CNN (4 conv blocks) | 128x128 | ~103 K | 98.41% | 0.980 | 132 |
| ResNet18, trained from scratch | 224x224 | ~11.2 M | 97.10% | 0.961 | 241 |
| **ResNet18, ImageNet-pretrained (fine-tuned)** | 224x224 | ~11.2 M | **99.31%** | **0.990** | **57** |

- Fine-tuning reduces the number of errors by about 57% compared with the CNN baseline.
- Pretraining is the only difference between the last two rows (same architecture, optimizer, learning rate, epoch limit): it adds about 2.2 accuracy points.
- ROC-AUC (one-vs-rest, macro) is above 0.999 for every model, so it saturates on this dataset and is not used to compare models.
- Training time per epoch: baseline CNN `around 1.5 minutes`, ResNet18 `around 3.25 minutes`.

### Weakest classes (F1 on the test set)

| Class | Baseline CNN | ResNet18 pretrained |
|---|---|---|
| Corn - Cercospora leaf spot / Gray leaf spot | 0.855 | 0.901 |
| Corn - Northern Leaf Blight | 0.929 | 0.944 |
| Tomato - Early blight | 0.932 | 0.962 |
| Tomato - Septoria leaf spot | 0.961 | 0.989 |
| Tomato - Late blight | 0.967 | 0.988 |
| Tomato - Spider mites | 0.974 | 0.986 |

Fine-tuning improves every one of these classes. The two corn diseases remain the weakest.

![Confusion matrix](results/resnet18_pretrained/confusion_matrix.png)

### Most frequent confusions (ResNet18 pretrained, test set)

| # | True class | Predicted as | Errors | Images in true class | Share of true class |
|---|---|---|---|---|---|
| 1 | Corn - Cercospora leaf spot / Gray leaf spot | Corn - Northern Leaf Blight | 9 | 77 | 11.7% |
| 2 | Corn - Northern Leaf Blight | Corn - Cercospora leaf spot / Gray leaf spot | 6 | 148 | 4.1% |
| 3 | Tomato - Early blight | Tomato - Target Spot | 6 | 150 | 4.0% |
| 4 | Tomato - Septoria leaf spot | Tomato - Target Spot | 3 | 266 | 1.1% |
| 5 | Tomato - Target Spot | Tomato - Spider mites | 3 | 211 | 1.4% |
| 6 | Tomato - Bacterial spot | Tomato - Yellow Leaf Curl Virus | 3 | 319 | 0.9% |
| 7 | Apple - healthy | Blueberry - healthy | 3 | 247 | 1.2% |
| 8 | Corn - Common rust | Corn - Northern Leaf Blight | 2 | 179 | 1.1% |
| 9 | Potato - Late blight | Tomato - Late blight | 2 | 150 | 1.3% |
| 10 | Tomato - Spider mites | Tomato - Target Spot | 2 | 251 | 0.8% |

*Share of true class = errors in the pair / number of test images of the true class. Total test errors: about 57 out of 8,318.*

### Error analysis

The ten pairs above account for 39 of the roughly 57 misclassified test images (about 68%). The largest confusion is between two corn diseases: Cercospora leaf spot / Gray leaf spot is predicted as Northern Leaf Blight (9 images, 11.7% of that class) and the reverse happens for 6 images. Most of the remaining errors stay within the same crop, mainly tomato, where Target Spot appears as the wrong prediction in three of the ten pairs (11 images, coming from Early blight, Septoria leaf spot and Spider mites).

1. **Similar symptom patterns**: Corn and tomato leaves show visually similar disease symptoms in terms of shape, distribution, and severity, making different disease classes difficult to distinguish.

2. **Limited leaf visibility**: Many images show only a partial view of the leaf, while some symptoms are widespread or partially obscured.

3. **Image quality and lighting**: Similar backgrounds across corn images and poor lighting conditions in some tomato images reduce the visibility of distinctive symptoms.

## Dataset

- PlantVillage, 39 classes (38 crop/disease classes plus `Background_without_leaves`), about 55,000 images.
- Split: 70% train / 15% validation / 15% test, stratified by class, `random_state=42`.
- Train augmentation: random horizontal flip (p=0.5) and random rotation (15 degrees). Validation and test use resize and normalisation only (ImageNet mean/std).
- The dataset is not stored in this repo. Download it and place it at `data/raw/Plant_leave_diseases_dataset/` (one sub-folder per class): `https://data.mendeley.com/datasets/tywbtsjrjv/1` (without augmentation version).

## Method

- **Baseline CNN:** 4 blocks of Conv-BatchNorm-ReLU-MaxPool (16, 32, 64, 128 channels), global average pooling, dropout, linear layer. Adam, lr 1e-3, up to 30 epochs, 128x128 input.
- **ResNet18:** `torchvision` ResNet18 with the last layer replaced by a 39-way linear layer. Adam, lr 1e-4, batch size 64, up to 8 epochs with early stopping (patience 3), 224x224 input. The checkpoint with the best validation accuracy is kept.
- **Evaluation:** accuracy, macro/weighted precision, recall and F1, per-class metrics, confusion matrix, one-vs-rest ROC-AUC (`src/` evaluation code). The test set is used once, with the best validation checkpoint.

## Limitations

- The split is by image, not by leaf. PlantVillage contains several photos of the same leaf, so near-duplicates may appear in both train and test and the scores may be optimistic compared with photos taken in the field.
- The images are lab-style photos with a plain background. Performance on real field photos was not measured.
- The model is a closed-set classifier: for a leaf outside the 39 classes it still returns one of them. The demo shows a warning when confidence is low, which is only a rough indicator.
- Each configuration was trained once (a single seed), so run-to-run variance is unknown. The two non-pretrained/pretrained ResNet18 runs and the baseline were trained on different platforms (Colab and Kaggle) with the same code.
- Lesson learned: evaluating a model at a different input size than it was trained on dropped accuracy from about 99% to about 90%, so the input size is now printed at train and test time.

## Run it

### Setup

1. Clone the repository
```bash
git clone https://github.com/slayerabc/plantvillage-leaf-transfer-learning.git
cd plantvillage-leaf-transfer-learning
```

2. Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell/CMD)
# source .venv/bin/activate     # Linux / macOS
```

3. Install PyTorch first (GPU build only for trainning: https://pytorch.org/get-started/locally/)
```bash
python -m pip install torch torchvision
```

4. Install the remaining dependencies
```bash
python -m pip install -r requirements.txt
```

### Run the demo

Download the pretrained checkpoint (~128 MB, not stored in git) from
[Google Drive](https://drive.google.com/file/d/1INIO0K-T2pQDL0JD8jlY2_6s0upQXGxI/view?usp=sharing)
and put it at `models/resnet18_pretrained/best.pth`. `classes.json` is already in the repo.

```bash
python -m app.app
```

Then open http://127.0.0.1:7860. Run the command from the project root.

### Run the tests

```bash
python -m pytest tests/ -v
```
## Repository structure

```
app/            Gradio demo
assets/examples examples for Gradio demo
config/         hyperparameters / configs
data/           raw, interim, processed (git-ignored)
models/         checkpoints (git-ignored)
results/        metrics.json, per_class.csv, confusion matrices, training histories
src/
  data/         dataset, split, transforms
  models/       CNN, metrics
  engine/       training and evaluation
tests/          data loader tests
classes.json    class order used by the model
```