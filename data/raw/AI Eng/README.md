# FaceInvest — Student Data Package

## What's here

```
AI Eng/
├── projects_technology.xlsx   # 2,406 Kickstarter Technology projects
├── projects_technology.csv    # same data, CSV form (easier to open)
├── faces/                     # 2,406 cropped face images, one per project
│   ├── 1701254199.png
│   ├── ...
├── splits/
│   ├── train.csv              # 1,684 project_ids used for training
│   ├── val.csv                #   361 for validation
│   └── test.csv               #   361 held out for final testing
├── starter_notebook.py        # minimal end-to-end example
└── README.md                  # this file
```

## Data description

| Column | Meaning |
|---|---|
| `project_id` | Unique Kickstarter project identifier (string). **Matches the filename in `faces/`.** |
| `creator_id` | Kickstarter creator identifier (string). |
| `state` | `successful` or `failed` — this is the prediction target. |
| `is_successful` | 1 if `state == 'successful'`, else 0. |
| `category_parent` | Always `Technology` (we filtered to this category). |
| `category_name` | Sub-category inside Technology (e.g. "Software", "Hardware"). |
| `country` | Creator's country (US or GB, primarily). |
| `gender` | `Man` or `Woman` (inferred by DeepFace on the creator avatar). |
| `is_man` | 1 if Man, else 0. |
| `goal` | Funding goal in original currency. |
| `static_usd_rate` | Exchange rate to USD. |
| `usd_goal` | `goal × static_usd_rate` (recommended feature). |
| `log_usd_goal` | `log(1 + usd_goal)` (better distribution for modeling). |
| `campaign_duration_days` | Days between launch and deadline. |
| `prep_duration_days` | Days between creation and launch. |
| `blurb_length` | Character length of the blurb. |
| `name_length` | Character length of the project name. |
| `blurb_word_count` | Word count of the blurb. |
| `image_pixels` | Pixel area of the face region inside the original avatar. |
| `name` | Project title (text). |
| `blurb` | Project short description (text). |
| `face_crop_path` | Relative path to the face image in `faces/`. |
| `split` | `train`, `val`, or `test`. |

## Matching faces to projects

Each row's `project_id` matches a file `faces/{project_id}.png`. Example:

```python
import pandas as pd
from PIL import Image

df = pd.read_csv("projects_technology.csv", dtype={"project_id": str})
row = df.iloc[0]
img = Image.open(f"faces/{row['project_id']}.png")
print(row["name"], row["state"], img.size)
```

## Prediction task

Given a project's **face crop**, funding goal, and text, predict whether the project
will be `successful` (reaches its goal) or `failed`. Evaluate with ROC-AUC on the
test split.

## Baseline results (to beat)

See the working paper for the full table. Key numbers on the test set:

| Features | Model | Test ROC-AUC |
|---|---|---|
| Tabular only (no face) | XGBoost | 0.780 |
| Text (name + blurb TF-IDF) | XGBoost | 0.646 |
| FaceNet face only | XGBoost | 0.646 |
| **Tab + Text + Face** | **XGBoost** | **0.815** |

The face alone is a weak but significantly-above-chance predictor. Adding it to the
tabular + text model gives roughly +1 point of AUC.

## How the crops were produced

Source avatars are the creator's Kickstarter profile photo (medium size, 160×160 PNG).
Faces were detected and cropped using MTCNN (from `facenet-pytorch`) with a 20-pixel
margin, then resized to the crop's natural size. If MTCNN failed to detect a face,
the project was dropped from this release.

## Quick start

```
python starter_notebook.py
```

The starter script loads the Excel, opens a few face crops, trains a logistic
regression on simple tabular features, and prints the test AUC.
