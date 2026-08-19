# FaceInvest — Predicting Kickstarter Funding Success

This course project predicts whether a Kickstarter **Technology** project will
successfully reach its funding goal. Each project has three possible sources of
information:

- **Tabular data:** funding goal, campaign length, country, category, and other structured fields.
- **Text:** the project name and short description (blurb).
- **Face image:** a cropped photograph of the project's creator.

The main prediction target is `y_is_successful` / `is_successful`: `1` means the project
reached its goal and `0` means it failed. The main evaluation metric is **ROC-AUC**:
`0.50` is chance-level and higher is better.

## Assignment requirements

Complete and compare the following models. During development, use validation for model
selection; evaluate each final model on test only once.

| Task | Input allowed | Required model | Final result |
|---|---|---|---|
| 1. Tabular baseline | Numeric and categorical features only | PyTorch MLP | Test ROC-AUC |
| 2. Text only | `name` + `blurb` only | TF-IDF + MLP, LSTM, or BERT | Test ROC-AUC |
| 3a. Face only | Face crop only | Small CNN trained from scratch | Test ROC-AUC |
| 3b. Face only | Face crop only | Frozen pretrained face model + classifier | Test ROC-AUC |

For Task 3b, FaceNet pretrained on VGGFace2 is a strong choice because its training images
were faces rather than generic objects.

## Dataset

The original course archive is at:

```text
../FaceInvest Project Instructions and Data/data for practice project.zip
```

It contains 2,406 projects and one face crop per project. Use the official fixed split:

| Split | Projects | Purpose |
|---|---:|---|
| Train | 1,684 | Fit model weights and preprocessing |
| Validation | 361 | Tune hyperparameters and early-stop |
| Test | 361 | Final, one-time evaluation |

### Critical: avoid data leakage

Never use outcome columns as input features, including:

```text
y_is_successful, is_successful, y_pledged_usd, y_percent_funded,
y_backers_count, pledged, usd_pledged, percent_funded, backers_count
```

They contain information known only after the campaign outcome.

## Planned structure

```text
faceinvest/
├── data/raw/                # Extracted course data; ignored by Git
├── notebooks/               # EDA and each modelling task
├── src/                     # Reusable datasets, models, training helpers
├── outputs/                 # Figures, learning curves, predictions, metrics
├── README.md
└── .gitignore
```

## Step-by-step plan

1. Extract the supplied archive into `data/raw/`; check columns, class balance, split sizes,
   and that each `project_id` matches a face image.
2. Create an EDA notebook: missing values, feature distributions, and a small face-image grid.
3. **Task 1:** one-hot encode `country` and `category_name`, standardise numeric fields from
   the training split only, and train a compact MLP with binary cross-entropy.
4. **Task 2:** combine `name` and `blurb`; start with TF-IDF + MLP, then try LSTM/BERT if time permits.
5. **Task 3a:** resize faces consistently (for example 64×64), train a small CNN from scratch,
   use light augmentation and early stopping.
6. **Task 3b:** extract frozen FaceNet embeddings (512 dimensions) and train an MLP or logistic-regression head.
7. Choose models by validation ROC-AUC, evaluate test once, and save `outputs/final_metrics.json`.
8. Write a 3–5 page report explaining methods, results, learning curves, limitations, and responsible use.

## Environment

Install the main packages in your Python environment:

```bash
pip install torch torchvision pandas scikit-learn matplotlib pillow openpyxl tqdm jupyter
```

Optional packages for pretrained face and Transformer experiments:

```bash
pip install facenet-pytorch transformers
```

## Experiment hygiene checklist

- Fit scalers, encoders, and vocabularies on training data only.
- Do not tune against test data.
- Log training loss, validation loss, and validation ROC-AUC each epoch.
- Use a fixed random seed and record important hyperparameters.
- Keep Tasks 1–3 single-modality: do not mix tabular, text, and image inputs.
- Treat face-based predictions as an educational experiment, not a real-world decision tool.

## Optional extensions

- Compare FaceNet against a generic ImageNet ResNet.
- Combine tabular, text, and face embeddings in a three-tower model.
- Explore public founder photos only as a carefully qualified, non-scientific demonstration.

## Deliverables

Submit one ZIP file containing a 3–5-page report PDF, runnable source code/notebooks, and
a JSON or CSV file with final test metrics.
