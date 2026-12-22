# Classifying plants from a small, messy image set

Can simple models identify plants from a small, messy set of photos? Logistic regression trained on features from a pretrained neural network reached **87% test accuracy across 15 classes**, close to the 88% we reported for fine-tuning the network itself, and it trained much faster.

Team project (3 people) for ISyE 6740, Computational Data Analytics, Georgia Tech.

## The problem

Recognizing plants and produce from photos is useful for self-checkout and crop monitoring, but labeled images are often scarce and noisy. We tested whether a lightweight approach could work with limited data and computing power.

## The approach

1. **Label:** the [source dataset](https://www.kaggle.com/datasets/omrathod2003/140-most-popular-crops-image-dataset) contained ads, nutrition labels and unrelated products, so the team hand-picked usable images. This repo has about 2,000 of them (1,615 for training, 404 for testing) in 15 classes. We deliberately included look-alikes such as garlic and scallions.
2. **Extract features:** each image goes through a pretrained ResNet-18 with its final layer removed, giving 512 numbers per image.
3. **Classify:** k-NN, SVM and logistic regression are trained on those features.
4. **Compare:** a ResNet-18 fine-tuned on the same images serves as the baseline.

## Results

| Model | 5-fold cross-validation | Test accuracy |
|---|---|---|
| **Logistic regression** (C = 0.1) | 87.5% | **86.6%** |
| SVM, linear kernel (C = 0.01) | 86.4% | 85.4% |
| k-NN (k = 5, distance-weighted) | 83.0% | 82.7% |
| ResNet-18, fine-tuned (baseline) | not run | 88% (from the project report) |

The first three rows were rescored in December 2026 on the saved features in `notebooks/`, with settings chosen by cross-validation on the training set only. The project report gave 91% for logistic regression, but that came from an earlier version of the data with 9 classes, so it can't be compared with the other models.

- Most confusion was between look-alikes: garlic and scallions, strawberries and raspberries.

## What's in this repo

| Path | Contents |
|---|---|
| `plant-classifer.py` | Main script: extracts features, trains three classifiers and plots the features |
| `fruits train/`, `fruits test/` | Labeled images, one folder per class |
| `notebooks/resnet_features.ipynb` | Feature extraction |
| `notebooks/logreg.ipynb`, `notebooks/knn.ipynb`, `notebooks/SVM no CV.py` | Tuning and evaluation for each model |
| `notebooks/CNN.py` | Fine-tuned ResNet-18 baseline |
| `notebooks/Feature Extraction HOG and LBR and PCA.py` | Classical image features, for comparison |

## Running it

```
pip install torch torchvision scikit-learn numpy matplotlib tqdm
python plant-classifer.py
```

Run it from the repo folder. It prints accuracy for each classifier and saves a plot to `plot.png`. The script uses near-default settings, so its numbers may differ from the tuned results above.

## Limitations

- The images were hand-picked, so accuracy on everyday photos would probably be lower.
- 13 images appear in both the training and test folders (about 3% of the test set), which slightly inflates test accuracy.
- The fine-tuned baseline was not rerun, so its comparison with the other models is approximate.
