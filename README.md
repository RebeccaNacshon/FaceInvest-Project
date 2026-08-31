# FaceInvest

## Predicting Kickstarter Success From Numbers, Text, and Face Images

FaceInvest is a teaching project for binary classification with three distinct data modalities:

- campaign metadata such as funding goal, duration, country, and category;
- project text: the title and short blurb;
- a cropped creator face image.

The aim is not simply to find the largest score. The aim is to build each model carefully, compare the modalities fairly, and explain what the results do and do not mean.

## Table of Contents

- [The Question](#the-question)
- [Results](#results)
- [Dataset and Target](#dataset-and-target)
- [Experimental Rules](#experimental-rules)
- [Task 1: Tabular MLP](#task-1-tabular-mlp)
- [Task 2: Text-Only TF-IDF + MLP](#task-2-text-only-tf-idf--mlp)
- [Task 3: Face-Only Models](#task-3-face-only-models)
- [Evaluation and Confidence Intervals](#evaluation-and-confidence-intervals)
- [Build It Yourself](#build-it-yourself)
- [Use the Demo App](#use-the-demo-app)
- [Repository Guide](#repository-guide)
- [Responsible Interpretation](#responsible-interpretation)

## The Question

For every historical Kickstarter Technology project, we know the campaign information available before its funding outcome is known. We train a model to predict:

```text
is_successful = 1  -> campaign reached its funding goal
is_successful = 0  -> campaign did not reach its funding goal
```

A model returns a score between 0 and 1. A score of `0.70` means that, according to patterns learned from past examples, it estimates a 70% chance of success. It is not a promise, a causal explanation, or financial advice.

## Results

Every result below uses the supplied fixed split: 1,684 training projects, 361 validation projects, and 361 held-out test projects. Models were chosen by validation AUC and evaluated once on the test set.

| Task | Input modality | Model | Test AUC | 95% bootstrap CI |
| --- | --- | --- | ---: | --- |
| 1 | Numbers and categories | PyTorch MLP | 0.846 | [0.803, 0.889] |
| 2 | Title and blurb only | TF-IDF + PyTorch MLP | 0.650 | [0.594, 0.704] |
| 3a | Face crop only | CNN trained from scratch | 0.492 | [0.435, 0.553] |
| 3b | Face crop only | Frozen VGGFace2 FaceNet + MLP head | 0.618 | [0.563, 0.679] |

The campaign metadata is the strongest signal in this dataset. Text carries some predictive signal, while face-only prediction is weak. The face-specific pretrained backbone improves over the scratch CNN, but neither face model approaches the tabular baseline. That conclusion is as valuable as a high score: additional complexity must earn its place through fair evaluation.

The machine-readable final results are in `outputs/final_metrics.json`.

### Can We Accurately Predict Kickstarter Success?

For this dataset, the Task 1 metadata model has **good ranking performance**:
its test ROC-AUC is `0.846`, with a bootstrap 95% confidence interval of
`[0.803, 0.889]`. In practical terms, it usually assigns a higher score to a
successful historical campaign than to an unsuccessful one.

This does **not** mean the model can accurately guarantee whether an individual
future campaign will succeed. ROC-AUC measures ranking across many examples, not
the certainty of a single prediction. The dataset is limited to Kickstarter
Technology projects, and important factors such as audience, marketing, timing,
product quality, and press coverage are not represented. Treat the result as an
educational demonstration of predictive patterns in historical data.

## Dataset and Target

The data directory contains one row per Kickstarter Technology project and one matching face crop per project. The `project_id` connects a row to `faces/{project_id}.png`.

### Inputs Available Before the Outcome

| Group | Examples |
| --- | --- |
| Numeric | `log_usd_goal`, `campaign_duration_days`, `prep_duration_days` |
| Derived metadata | `blurb_length`, `name_length`, `blurb_word_count`, `image_pixels` |
| Categorical | `country`, `category_name`, `is_man` |
| Text | `name`, `blurb` |
| Image | `faces/{project_id}.png` |

### Target Columns: Never Use as Inputs

The target is `is_successful`. The other `y_` columns are also outcomes:

- `y_pledged_usd`
- `y_percent_funded`
- `y_backers_count`

These fields are known only after a campaign ends. Feeding them to a model would be **data leakage**: the model would effectively be given the answer during training.

## Experimental Rules

A trustworthy experiment follows four rules.

1. **Use the supplied splits.** Do not shuffle or recreate them.
2. **Fit learned preprocessing on training data only.** The validation and test sets must use the already-fitted scaler, encoder, or vectorizer.
3. **Tune on validation, not test.** Early stopping and architecture decisions use validation AUC.
4. **Use test once.** Test AUC is the final estimate of performance on unseen data.

This is the machine-learning equivalent of keeping an answer key sealed until the exam is finished.

## Task 1: Tabular MLP

Task 1 uses features that are neither the complete text nor raw image pixels:

```text
log_usd_goal, campaign_duration_days, prep_duration_days,
blurb_length, name_length, blurb_word_count, image_pixels,
is_man, country, category_name
```

The length and pixel-area fields are derived metadata. They are allowed in this task, but they are not used in the text-only or face-only tasks.

### Step 1: Prepare the Features

Numeric columns can have different scales. Funding values may be thousands while duration is measured in days. Standardization makes each numeric feature comparable:

$$
x_{scaled} = \frac{x - \mu_{train}}{\sigma_{train}}
$$

Here $\mu_{train}$ and $\sigma_{train}$ are calculated from the training split only. Categories such as `country` are converted to one-hot values:

```text
country = US  -> [1, 0]
country = GB  -> [0, 1]
```

The project implements this with `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` in `train_model.py`.

### Step 2: Define the MLP

An MLP, or multi-layer perceptron, is a sequence of learned matrix operations. The first layer calculates:

$$
z_1 = W_1x + b_1
$$

Then ReLU adds non-linearity:

$$
ReLU(z) = max(0, z)
$$

The final layer produces one logit $z$. Sigmoid maps it to a probability-like value:

$$
\hat{p} = sigmoid(z) = \frac{1}{1 + e^{-z}}
$$

In Python, the essential model is:

```python
class TabularMLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, features):
        return self.network(features).squeeze(1)
```

`Dropout(0.2)` randomly disables 20% of hidden activations during training. This discourages the network from memorizing individual rows.

### Step 3: Train With Binary Cross Entropy

`BCEWithLogitsLoss` compares raw logits with binary targets. For one example:

$$
L = -[y\log(\hat{p}) + (1-y)\log(1-\hat{p})]
$$

Adam uses gradients of this loss to update each weight. The training loop repeats: load a batch, predict, calculate loss, backpropagate, and update weights. The best validation-AUC checkpoint is saved.

Run it with:

```bash
python train_model.py
```

## Task 2: Text-Only TF-IDF + MLP

Task 2 sees only the project title and blurb. No campaign numbers, category, gender, or face image are provided to it.

### TF-IDF: Turning Words Into Numbers

First we combine text:

```python
text = name + " " + blurb
```

TF-IDF assigns each vocabulary word a numeric weight. Its two components are:

$$
TFIDF(t, d) = TF(t, d) \times IDF(t)
$$

- **Term frequency** $TF(t, d)$: how often term $t$ occurs in document $d$.
- **Inverse document frequency** $IDF(t)$: larger for words that are rare across documents and therefore more distinctive.

Words like "the" appear everywhere and have low IDF. More distinctive campaign terms can receive higher weight. The vectorizer learns up to 300 word and two-word-phrase features from the training split only.

### Text MLP

Each 300-value TF-IDF vector is passed to a small MLP:

```python
self.network = nn.Sequential(
    nn.Linear(300, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 1),
)
```

This is a valid text-only route because the assignment permits TF-IDF plus an MLP. It also establishes a useful baseline before attempting more complex LSTM or BERT approaches.

Run it with:

```bash
python train_text_model.py
```

## Task 3: Face-Only Models

Task 3 answers a narrow question: how well can face crops alone rank campaign outcomes? Both models receive only image tensors and labels. They never receive goal, country, category, or project text.

### Shared Image Preparation

Every face crop is converted to RGB, resized, converted to `float32`, and normalized. A PyTorch image tensor has shape:

```text
(batch_size, channels, height, width)
```

For a 64 by 64 RGB image, one example has shape `(3, 64, 64)`.

### Task 3a: CNN From Scratch

A convolutional neural network learns local visual patterns using small filters. At one position, a convolution calculates a weighted sum of nearby pixels:

$$
output(i, j) = \sum_{u,v,c} kernel(u,v,c) \cdot image(i+u,j+v,c)
$$

The scratch CNN has three convolution blocks. Each convolution learns filters, ReLU keeps useful positive activations, and max pooling reduces spatial size. Global average pooling converts the final feature maps into a fixed 64-value vector. A linear layer turns that vector into a logit.

All weights start randomly. With 1,684 training images, this is difficult: a CNN must learn edges, shapes, and useful higher-level patterns from relatively little data. The weak result is evidence of that limitation, not a failed experiment.

### Task 3b: Frozen Pretrained FaceNet

Transfer learning starts from a model trained on a large, related dataset. The project uses `InceptionResnetV1(pretrained="vggface2")` from `facenet-pytorch`.

FaceNet is appropriate because VGGFace2 contains face images, like this assignment's face-crop input. It produces a 512-value embedding:

```text
160 x 160 normalized face crop -> frozen FaceNet -> 512-value embedding -> MLP head -> logit
```

FaceNet’s weights are frozen. Only this assignment’s small MLP head is trained. This isolates the value of pretrained face representations and avoids trying to fine-tune 27.9 million parameters on a small dataset.

Run both face experiments with:

```bash
python train_face_models.py
```

## Evaluation and Confidence Intervals

### ROC-AUC

ROC-AUC measures whether a model tends to give a successful project a larger score than an unsuccessful one. It can be interpreted as:

$$
AUC = P(score(successful) > score(unsuccessful))
$$

An AUC of `0.50` is random ranking. AUC is preferable to only reporting accuracy because it evaluates ranking across all thresholds.

### Bootstrap 95% Confidence Interval

A test set is a sample, so its AUC has uncertainty. The project estimates a 95% confidence interval by repeatedly sampling the test predictions with replacement, recomputing AUC, and taking the 2.5th and 97.5th percentiles.

```python
for _ in range(1000):
    indices = rng.integers(0, len(labels), len(labels))
    aucs.append(roc_auc_score(labels[indices], scores[indices]))
low, high = np.percentile(aucs, [2.5, 97.5])
```

Overlapping intervals do not prove two models are equal, but they are a useful warning against overstating small differences.

## Build It Yourself

### 1. Create the Environment

```bash
conda env create -f environment.yml
conda activate AI10
```

The project uses PyTorch, scikit-learn, Pillow, Streamlit, and `facenet-pytorch`.

### 2. Train Every Required Model

Run the scripts in this order:

```bash
python train_model.py
python train_text_model.py
python train_face_models.py
```

Each script:

1. loads the supplied fixed splits;
2. fits preprocessing on training data only;
3. trains using PyTorch `Dataset`/`DataLoader` batches;
4. selects the checkpoint with the best validation AUC;
5. evaluates the selected checkpoint on test once;
6. writes final AUC and bootstrap confidence interval to `outputs/final_metrics.json`.

### 3. Inspect the Final Metrics

```bash
cat outputs/final_metrics.json
```

### 4. Read the Notebooks

Use the notebooks as a guided path:

1. `01_data_setup_and_eda.ipynb`: understand rows, columns, labels, and splits.
2. `01_logistic_regression_baseline.py`: see a simple non-neural baseline.
3. `02_mlp_classifier.ipynb`: understand the tabular MLP.
4. `03_tfidf_image_multimodal_mlp.ipynb`: historical exploration only; it is not part of the required submitted pipeline.
5. `04_cnn_face_image_classifier.ipynb`: explore CNN image processing.

## Use the Demo App

The Streamlit interface deliberately demonstrates **Task 1 only**. It is an
interactive way to see the trained tabular MLP make one prediction from the same
pre-launch metadata it used during training:

```bash
streamlit run app.py
```

Open `http://localhost:8501` after Streamlit starts.

### How the UI Works

1. Enter the funding goal, campaign duration, and preparation duration.
2. Enter the supplied derived metadata: title length, blurb length, blurb word
    count, and detected face-crop area.
3. Choose the supplied country, technology subcategory, and inferred-gender
    value.
4. Select **Predict success probability**.

The app applies the saved Task 1 scaler and one-hot encoder, passes the result
to the saved PyTorch MLP, applies sigmoid, and displays the resulting estimate.
It does not upload or analyze a person's image and it does not read title or
blurb text. That is intentional: the separate Task 2 and Task 3 experiments
measure those modalities fairly.

### Example Prediction Flow

```text
form values
     -> saved StandardScaler + OneHotEncoder
     -> saved TabularMLP
     -> sigmoid(logit)
     -> displayed probability
```

If the model artifacts are missing, train Task 1 first with `python
train_model.py`, then restart Streamlit.

## Repository Guide

```text
faceinvest/
├── app.py                    # Task 1 tabular-model demonstration
├── train_model.py            # Task 1: tabular MLP
├── train_text_model.py       # Task 2: TF-IDF + MLP
├── train_face_models.py      # Task 3a/3b: scratch CNN and FaceNet
├── outputs/
│   └── final_metrics.json    # Final AUCs and bootstrap intervals
├── models/                   # Saved checkpoints and preprocessors
├── data/raw/AI Eng/
│   ├── projects_technology.csv
│   ├── faces/
│   └── splits/
├── notebooks/                # Learning notebooks
├── requirements.txt
└── environment.yml
```

## Responsible Interpretation

This project studies associations in one historical dataset. It cannot tell whether a person deserves funding, whether a project is good, or why a campaign succeeds. Face-only models are especially limited and may reflect dataset and social biases. Do not use predictions for funding decisions, employment, screening people, or claims about a person’s character, ability, or identity.
