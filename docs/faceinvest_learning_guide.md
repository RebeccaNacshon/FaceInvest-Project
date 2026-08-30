# FaceInvest: Incremental Project Tutorial

## Working agreement

We advance one checkpoint at a time. At each checkpoint you run a small piece of
code, inspect the result, explain it in your own words, and only then move on.
We do not add a complicated model just because it might increase a score.

## Goal and metric

The target is whether a Kickstarter project reaches its funding goal. A classifier
estimates a probability:

    p = P(successful = 1 | information available before the outcome)

The main metric is ROC-AUC. For one randomly selected successful project `i` and
one failed project `j`, it is the probability the successful project scores higher:

    AUC = P(score_i > score_j | y_i = 1, y_j = 0)

`0.50` means chance ranking; `1.00` means perfect ranking. Accuracy depends on a
chosen cutoff (for example 0.5), so AUC is a better first comparison.

## Checkpoint 0 - environment

### Why

Reliable paths and packages prevent confusing failures before modelling begins.

### Run in Terminal

    cd /Users/rebeccanacshonov/anaconda_projects/AI10/AI/faceinvest
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    jupyter notebook

If you prefer Anaconda Navigator, create a Python environment there, install the
packages in `requirements.txt`, and open this project directory with Jupyter.

### Folder map

- `data/raw/AI Eng/`: supplied table, fixed splits, and images.
- `notebooks/`: our analysis and modelling work.
- `docs/`: learning material and report assets.
- `outputs/`: charts, metrics, and saved predictions.

## Checkpoint 1 - supplied starter baseline

### Purpose

The starter script is not a final model. It proves the full pipeline works:
load data, split it, preprocess it, train, and evaluate. A small baseline is
important because every later model must beat it fairly.

### First edit: correct the data path

The original starter script was next to the CSV; it now sits in `notebooks/`.
Replace its `HERE` and CSV-reading lines with:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / 'data' / 'raw' / 'AI Eng' / 'projects_technology.csv'
df = pd.read_csv(DATA_PATH, dtype={'project_id': str})
```

`Path(__file__)` is this script's location. `.resolve()` makes it absolute.
`.parents[1]` moves from `notebooks/` to the project root. `/` joins path pieces
safely. An ID is text, not a quantity, so `project_id` is explicitly read as text.

### Split code

```python
train = df[df['split'] == 'train']
val = df[df['split'] == 'val']
test = df[df['split'] == 'test']
```

The condition makes a True/False mask; pandas retains the True rows. Training
data learn model weights. Validation data select settings. Test data are used only
after the model is selected. Changing a model after seeing test AUC leaks test
information and makes its score unreliable.

### Feature arrays

`X` conventionally means input matrix and `y` target vector. Rows are projects;
columns are features. `.to_numpy(float)` converts the pandas table into numeric
arrays understood by scikit-learn.

### Standardisation

```python
scaler = StandardScaler().fit(Xtr)
Xtr_scaled = scaler.transform(Xtr)
```

For each feature, the scaler learns training mean `mu` and standard deviation
`sigma`, then transforms values using `z = (x - mu) / sigma`. It must fit only on
training data. Applying the same fitted scaler to validation/test is correct;
fitting a fresh scaler on them would leak information.

### Logistic-regression mathematics

```text
logit = w dot x + b
p = 1 / (1 + exp(-logit))
```

The weighted sum is converted to probability by sigmoid. Training minimises
binary cross-entropy:

```text
loss = -[y log(p) + (1-y) log(1-p)]
```

It strongly penalises confident wrong predictions. `max_iter=2000` gives the
optimiser room to converge. `class_weight='balanced'` gives the less frequent
class appropriate influence. `predict_proba(... )[:, 1]` selects each row's
probability for class 1, which ROC-AUC needs.

### Run and learn

Run:

    python notebooks/01_logistic_regression_baseline.py

Record split sizes and validation AUC. Initially discuss validation only. Is it
above 0.50? Is a training score much larger than validation? A large gap suggests
overfitting. Bring the exact output before we change any model code.

## Checkpoint 2 - exploratory analysis

Open `notebooks/01_data_setup_and_eda.ipynb` and run cells top to bottom.

### Why each section exists

- Imports and paths: ensure files are found; `assert` fails early when not.
- `head()` and `dtypes`: confirm correct file, columns, and types.
- Target/leakage list: blocks post-outcome columns from becoming inputs.
- Split table: verifies 1,684 train / 361 validation / 361 test projects.
- Missing-value table: tells us whether imputation is needed.
- Category counts: exposes rare categories before one-hot encoding.
- Target chart: checks class balance.
- Image-path test: confirms every spreadsheet row has a PNG.
- Image grid: checks face crops, colour channels, and image-size variation.

### Write down after EDA

Record total rows, split sizes, class proportion, missing columns, rare categories,
and missing images. These facts determine preprocessing and expose silent bugs.

## Checkpoint 3 - MLP Classifier on tabular data

The model used here is an **MLP Classifier (Multi-Layer Perceptron)**, a small
feed-forward neural network. `Tabular` describes the spreadsheet-like inputs;
`MLP` is the neural-network architecture. It is not a CNN, RNN, or LSTM, and it
is not the same thing as AUC:
ROC-AUC is the metric used to evaluate the model.

### Why an MLP

The structured columns are compact numeric/categorical inputs. One-hot encoding
turns categories into indicator columns. A small MLP can learn nonlinear effects:

```text
h = ReLU(W1 x + b1)
logit = W2 h + b2
p = sigmoid(logit)
```

The logistic baseline remains essential. If the MLP does not improve validation
AUC, prefer the simpler model.

### Prevent overfitting

- Start with one hidden layer of 16 or 32 units.
- Use early stopping at the best validation AUC.
- Add dropout only if training improves while validation worsens.
- Change one hyperparameter at a time and log the result.
- Never select a model using test performance.

### Are better models possible?

Gradient-boosted trees such as XGBoost or CatBoost often excel on tabular data and
are worthwhile optional benchmarks. The MLP is still appropriate because it is
the required PyTorch learning task. A better score is meaningful only when the
comparison, data split, and preprocessing are equally fair.

## Checkpoint 4 - text model

The text representation method is **TF-IDF** (term frequency-inverse document
frequency). TF-IDF is not itself a neural network; it converts words into
numeric features that a classifier can use.

Start with TF-IDF plus a small classifier. It is fast, interpretable, and suitable
for 1,684 training projects. It weights a word highly when common in one document
but uncommon across all documents:

```text
tfidf(term, document) = term_frequency * log(N / document_frequency)
```

DistilBERT can understand word order and context, but may overfit this small
dataset. Try it only after TF-IDF works, using a low learning rate, few epochs,
and early stopping. Text-only means title and blurb only: no goal or image data.

## Checkpoint 5 - face models

Train a deliberately small CNN first. Convolution filters slide across pixels to
learn local patterns. With only 1,684 training images, a large CNN can memorise
faces. Use a fixed image size, mild augmentation, and validation learning curves.

Then use frozen FaceNet embeddings. FaceNet maps a face to a 512-number vector
`e`; train only a small classification head:

```text
p = sigmoid(w dot e + b)
```

FaceNet is a sensible comparison because its pretraining data are faces. A generic
ImageNet ResNet is another valid benchmark, but its pretraining domain is weaker.

## Checkpoint 6 - honest final evaluation

Maintain an experiment table: features, preprocessing, architecture,
hyperparameters, best validation AUC, epoch selected, and notes. Choose models on
validation AUC, run each chosen model on test exactly once, and report both scores
and behaviour: learning curves, failure cases, and overfitting evidence.

## Next action

Do only Checkpoint 1: run `notebooks/01_logistic_regression_baseline.py`, run
the script, and send its exact output. We will interpret it together before any
new model is created.
