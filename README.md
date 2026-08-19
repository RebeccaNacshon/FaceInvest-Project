# FaceInvest

Predict whether a Kickstarter Technology project will be successful using its
structured project data, written description, and creator face image.

## Dataset and evaluation

- Target: `is_successful` (`1` = successful; `0` = failed).
- Official split: use the provided `train`, `val`, and `test` assignments.
- Main metric: ROC-AUC. Keep the test split untouched until the final result.

## Project roadmap

1. Extract the supplied data package into `data/raw/` and verify that every
   `project_id` has a matching face image.
2. Create an exploratory notebook: inspect missing values, class balance,
   feature distributions, and a sample of face crops.
3. **Task 1 — tabular only:** one-hot encode `country` and `category_name`,
   standardise numeric features using training data only, and train a PyTorch MLP.
4. **Task 2 — text only:** use `name` + `blurb` with TF-IDF plus an MLP (or an
   LSTM/BERT alternative).
5. **Task 3a — face only:** train a small CNN from scratch.
6. **Task 3b — face only:** extract embeddings with a frozen face-specific
   pretrained model such as FaceNet (VGGFace2), then train a classifier head.
7. Compare validation ROC-AUC during development. Use the provided test set once,
   at the end, and save final metrics in JSON/CSV.
8. Write the final 3–5-page report: methodology, a results table/plot for each
   task, final test AUCs, limitations, and responsible-use considerations.

## Intended structure

```
faceinvest/
├── data/          # local data only; excluded from Git
├── notebooks/     # exploratory and modelling notebooks
├── src/           # reusable feature/model code
├── outputs/       # charts, metrics, and saved predictions
└── README.md
```

The source archive remains in `../FaceInvest Project Instructions and Data/`.

> Never use outcome columns (`y_*`, pledged amount, percent funded, or backer
> count) as input features: doing so would leak the answer into the model.
