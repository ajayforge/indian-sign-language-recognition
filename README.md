# Indian Sign Language (ISL) Recognition (PRAICP-1000)

Image classifier that recognises **24 Indian Sign Language alphabet signs** (A to Y, without J and Z, which need motion), built with PyTorch transfer learning.

**Result:** Evaluation grade **B** on the DataMites capstone review.

## Problem
Recognise the sign shown in an image to support communication accessibility for the deaf and hard-of-hearing community in India.

## Dataset
- 4,972 RGB JPEG images, 24 classes (116 to 259 images per class), no corrupt files
- Download: <https://d3ilbtxij3aepc.cloudfront.net/projects/AI-Capstone-Projects/PRAICP-1000-IndiSignLang.zip> (about 80 MB, **not stored in this repo**). Place it next to the notebook as `isl.zip`.

## Key finding: leakage and shortcut checks
The images are consecutive video frames, so a normal random split would be misleading.
- 82% of images have a near-duplicate in the same class. A **random split would leak 74% of test images** into training
- Image size depends on the class (7 classes have non-standard sizes), so a model could cheat using image size. A size-only classifier reaches 12.4% (random guess is 4.2%)
- Fix: **contiguous block split with a 15-frame gap**, which cut test leakage to 8.6%. All images are resized to the same square shape

## Approach
1. Data understanding, duplicate removal, shortcut and leakage checks
2. Split: train 3,108 / val 383 / test 760 (720 gap frames dropped)
3. **MobileNetV2** (ImageNet pretrained), 2 stages: train the new head, then fine-tune the last 4 blocks
4. Augmentation (small rotations, crops, colour changes), class weights
5. Evaluation with leakage-aware and size-group breakdowns, centre-crop robustness test

## Results (test set, 760 images)
| Metric | Value |
|---|---:|
| Accuracy | **0.978** (743/760) |
| Macro F1 | 0.965 |
| Accuracy, test images without a near-duplicate in train | 0.976 |
| Accuracy, 17 standard-size classes | 0.992 |
| Accuracy, 7 large-size classes | 0.923 |

- Weak point: **class V** (12 of 17 errors), confused with U, L and W (all two-finger signs). Without V, the large-size classes are 100% correct
- Centre-crop test drops accuracy to 0.929, so the model is sensitive to framing
- Wilson interval is optimistic because neighbouring frames are not independent

## Limitations
- Few recording sessions; generalisation to new people, lighting and backgrounds is not proven
- Only static alphabet signs, no words or motion signs (J, Z)
- Trained on CPU only

## How to run
```bash
pip install -r requirements.txt
# put isl.zip next to the notebook
jupyter notebook PRAICP-1000_Indian_Sign_Language.ipynb
```
The notebook regenerates the model (`isl_mobilenetv2_best.pt`) and result files.

## Tech stack
Python, PyTorch, torchvision, scikit-learn, OpenCV, pandas, NumPy, matplotlib, seaborn, statsmodels
