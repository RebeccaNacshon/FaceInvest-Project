# FaceInvest: Models, Results, and How the Project Works

## What exists now

FaceInvest asks whether information available before a Kickstarter campaign ends can rank projects by their chance of success. The target is `is_successful`, and the main metric is ROC-AUC. The project uses a fixed train/validation/test split so that model comparisons are fair.

The project now has three model experiments and one user interface:

- `notebooks/01_logistic_regression_baseline.py` is the baseline script. It loads the table, selects seven numeric features, standardises them, trains logistic regression, and prints validation and test AUC.
- `notebooks/01_data_setup_and_eda.ipynb` is the data investigation notebook. It checks columns, target leakage, split sizes, missing values, categories, class balance, and face-image matching. It intentionally does not train a model.
- `notebooks/02_mlp_classifier.ipynb` trains the selected MLP Classifier neural network on structured columns and categories.
- `notebooks/03_tfidf_image_multimodal_mlp.ipynb` combines structured data, the real title and description, and real face-image pixels.
- `app.py` provides a Streamlit form for entering a project and uploading an image.

## The short conclusion

The **MLP Classifier is the best verified model in this repository** because it has the highest validation AUC. It is a feed-forward neural network that receives tabular (spreadsheet-like) inputs:

| Model | Validation AUC | Test AUC | Meaning |
|---|---:|---:|---|
| Logistic regression | 0.718 | 0.782 | Strong, simple baseline |
| MLP Classifier | **0.727** | **0.803** | Best current model |
| Multimodal MLP | 0.627 | 0.668 | Real-input experiment, not selected |

The multimodal model uses more information, but it performs worse. This is normal in machine learning: raw images and thousands of text features are difficult to learn from a small dataset. More inputs do not automatically mean more accurate predictions.

The scores are useful research measurements, not a guarantee for a future campaign. The dataset has only 2,406 projects and the face signal raises ethical and privacy concerns.

## Conda setup

Open a terminal and run:

```text
conda activate AI10
cd /Users/rebeccanacshonov/anaconda_projects/AI10/AI/faceinvest
python -m pip install -r requirements.txt
```

Use the same `AI10` kernel in VS Code or Jupyter. If the notebook reports that `pandas` or another package is missing, the notebook is using a different interpreter than the terminal. Select the `AI10` interpreter/kernel, then rerun.

## Checkpoint 1: run the baseline

```text
python notebooks/01_logistic_regression_baseline.py
```

The script first builds paths relative to its own location. This is why it works even when the terminal starts in another directory. It then creates three masks:

```text
train = df[df["split"] == "train"]
val = df[df["split"] == "val"]
test = df[df["split"] == "test"]
```

Training data fit the model. Validation data guide model choices. Test data stay untouched until the final model is selected. Looking at test AUC repeatedly would make it part of training and would produce an over-optimistic result.

The baseline uses numeric fields such as goal, duration, text length, word count, and the supplied gender indicator. `StandardScaler` learns its mean and standard deviation from training rows only. Logistic regression then produces a success probability, and ROC-AUC evaluates how well those probabilities rank projects.

Record the printed train, validation, and test counts and the validation AUC.

## Model 1: logistic-regression baseline

### Why we use it

Logistic regression is a simple and interpretable starting point. It gives every numeric feature a learned weight and converts the weighted sum into a probability with the sigmoid function. It answers an important question: can basic structured information predict anything at all?

### What it reads

The baseline uses seven numeric columns: goal, campaign duration, preparation duration, description length, title length, description word count, and the supplied gender indicator. It does not read the actual words or image pixels.

### What happens step by step

1. `pandas` loads the CSV into a table.
2. The supplied split column selects training, validation, and test rows.
3. The selected columns become `X`, and `is_successful` becomes `y`.
4. `StandardScaler` makes features comparable by subtracting the training mean and dividing by the training standard deviation.
5. `LogisticRegression` learns feature weights from training rows.
6. `predict_proba` produces a success score for each validation and test project.
7. ROC-AUC measures how well those scores rank successes above failures.

### Result

Validation AUC is `0.718`. This is the benchmark that every more complicated model must beat fairly.

## Model 2: MLP Classifier on tabular data

### Why we use it

An MLP, or multi-layer perceptron, is a small feed-forward neural network. The model class in the notebook is `MLPClassifier`. “Tabular” describes the spreadsheet-like input data; it is not the architecture name. Unlike logistic regression, an MLP can learn non-linear combinations of features. It is not a CNN, RNN, or LSTM.

### What it reads

It uses numeric columns plus the categories `country` and `category_name`. It still does not use the actual description words or image pixels.

### What happens step by step

1. Missing numeric values are replaced with training medians.
2. Categories are converted into one-hot columns such as `country_US`.
3. The preprocessing recipe is fitted only on training rows and reused for validation/test.
4. The MLP receives the resulting numeric vector.
5. A linear layer creates hidden values, `ReLU` allows non-linear patterns, and a final layer creates one raw score.
6. `BCEWithLogitsLoss` measures error for the yes/no target.
7. Backpropagation calculates how weights caused the error; Adam updates the weights.
8. After each epoch, validation AUC is measured. Early stopping restores the weights with the best validation AUC.

### Result and decision

Validation AUC is `0.727` and test AUC is `0.803`. This is the best current result, so it is the selected model for the structured-data track. The improvement over `0.718` is real in this experiment but modest; it should not be described as a highly accurate or production-ready predictor.

## Why not a CNN yet?

A CNN, or Convolutional Neural Network, is designed for image data. Its filters slide across an image and learn local patterns such as edges, shapes, and textures while preserving the arrangement of pixels. The selected MLP never receives image pixels, so a CNN would not belong inside that model. The multimodal notebook used raw resized pixels as a simple baseline, but that is not a CNN either. A proper CNN should be the next image-only experiment, evaluated separately before attempting another fusion model.

## Model 3: multimodal MLP

### Why we use it

This experiment tests whether combining different information sources improves ranking. It uses the actual title, complete description, and face image together with structured data.

### How text becomes numbers

The title and description are joined into one document. TF-IDF creates up to 300 word and two-word features. A word receives a larger value when it is important in one document but uncommon across the training documents.

### How images become numbers

Each real RGB face image is opened, resized to `32 x 32`, and flattened into `3,072` pixel values. Pixel values are divided by `255` so they are between `0` and `1`.

### What happens step by step

1. Tabular preprocessing creates 26 numeric/category features.
2. TF-IDF creates 300 text features from `name` and `blurb`.
3. Image processing creates 3,072 pixel features from the PNG files.
4. `numpy.concatenate` joins the three arrays into 3,398 inputs per project.
5. A larger MLP learns from the combined vector with dropout to reduce overfitting.
6. Validation AUC selects the best epoch.
7. The held-out test score is calculated once after selection.

### Result and decision

Validation AUC is `0.627` and test AUC is `0.668`, both below the tabular MLP. The pipeline genuinely reads the real text and images, but this simple fusion approach is not the best model. The likely problems are high-dimensional raw pixels, limited training data, and a model that does not learn strong separate representations for text and images.

## What prediction means

The model output is a score between `0` and `1`, displayed as a percentage. For example, `46.2%` means the model's estimated score for that project is `0.462` under this experiment's learned patterns. It does not mean that exactly 46 out of 100 similar campaigns will succeed, and it is not a funding recommendation.

Prediction must use the same preprocessing learned during training. A new project supplies its title, complete description, numeric campaign information, categories, and image. The title and description go through the saved TF-IDF vocabulary; the image is resized and scaled exactly as during training; then all arrays are joined before the model produces its score.

## AUC in plain language

ROC-AUC asks: if we randomly choose one successful and one unsuccessful project, how often does the model give the successful project the higher score?

- `0.50`: no useful ranking, similar to guessing
- `0.60-0.70`: weak to moderate ranking
- `0.70-0.80`: useful ranking in this dataset
- `1.00`: perfect ranking

AUC is not the same as accuracy. Accuracy requires a cutoff such as `50%`; AUC evaluates ranking across all possible cutoffs. Because this project is about ordering projects by estimated likelihood, AUC is the primary metric.

## User interface

Run the UI with Conda:

```text
conda activate AI10
cd /Users/rebeccanacshonov/anaconda_projects/AI10/AI/faceinvest
streamlit run app.py
```

The browser form accepts a project title, complete description, campaign values, category, country, and an uploaded PNG/JPG image. It displays the received image and prints the estimated probability. The current UI retrains the simple multimodal demo model when its cache is empty; it is a demonstration interface, not yet a deployed saved-model service. The tabular MLP remains the best verified model in the experiment table.

## Checkpoint 2: inspect the data

Open the EDA notebook:

```text
jupyter notebook notebooks/01_data_setup_and_eda.ipynb
```

Run cells from top to bottom. The cells have these jobs:

1. Import libraries and construct reliable paths.
2. Load the CSV and inspect rows, columns, and data types.
3. Define the target and list post-outcome columns that must not become features.
4. Verify the official 1,684 / 361 / 361 split.
5. Measure missing values and inspect numeric and categorical fields.
6. Visualise the target balance.
7. Confirm every project has a matching PNG and inspect training face crops.

The notebook should report no missing face images and should show the expected split sizes. If an assertion fails, fix that data or environment problem before building a model.

## What comes next

The next improvements should be separate text-only and image-only experiments. For images, use a small CNN or pretrained face embeddings rather than raw pixels. For text, compare TF-IDF with a carefully regularized classifier. Save the selected model and preprocessing objects so the UI uses a fixed trained model instead of retraining in memory.

Only after model selection should the chosen model be evaluated on the test split for the final report.

## Responsible-use boundary

This is an educational analysis, not a system for judging people. Face-derived signals can reproduce social and historical bias. Do not use the model for hiring, funding decisions, or assessment of individuals, and follow the data licence when sharing the supplied images.
