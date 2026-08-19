# FaceInvest learning guide

## How to use this guide

This guide is a companion for learning, not a solution to copy. Run one section,
read its explanation, inspect its output, then explain it in your own words. It
covers the starter script and EDA notebook currently in the repository. We will
extend it when we build each next model together.

## 1. The problem

For each project, we know information that existed before its outcome: structured
details, written pitch, and an image. A classifier estimates:

```text
p = P(successful = 1 | information available before launch)
```

`p` is a probability estimate, not a promise. A project with `p = 0.70` is
ranked above one with `p = 0.30`; it does not mean seven of ten copies must win.

### ROC-AUC

For a randomly selected successful project `i` and failed project `j`, AUC is:

```text
AUC = P(score_i > score_j | y_i = 1, y_j = 0)
```

It measures ranking without committing to a decision cutoff such as 0.5. `0.50`
is chance ranking and `1.00` is perfect ranking.

## 2. `starter_notebook.py`, line by line

### Docstring

The triple-quoted text at the top is documentation. It says the supplied script
loads tabular features, fits logistic regression, and reports AUC. It is not
executed as modelling code.

### `from pathlib import Path`

`Path` makes paths portable across systems. It prevents hard-coding a personal
computer's folder location.

### Imports

`pandas` reads the CSV into a table. `LogisticRegression` is a baseline
classifier. `roc_auc_score` measures ranking quality. `StandardScaler` puts
input features on comparable scales.

### `HERE = Path(__file__).parent`

`__file__` is the script path and `.parent` is its containing directory. The
supplied script originally expected the CSV beside it. In this repository, data
are in `data/raw/AI Eng`; we will adapt this path together. This demonstrates why
paths should be explicit rather than relying on the current working folder.

### `pd.read_csv(..., dtype={'project_id': str})`

This loads the table. An ID is a label, not a quantity, so reading it as text
preserves it exactly and avoids implying that larger IDs have larger meaning.

### Train, validation, test

```python
train = df[df['split'] == 'train']
val = df[df['split'] == 'val']
test = df[df['split'] == 'test']
```

`df[...]` filters rows with a Boolean condition. Training data learn parameters;
validation data choose settings; test data are untouched until the final report.
Changing a model after looking at test performance leaks test information.

### `feats = [...]`

This explicit list defines the allowed inputs. It intentionally excludes outcome
columns. Writing an explicit list is the simplest defence against leakage.

### `Xtr`, `ytr`, and `.to_numpy(float)`

By convention, `X` is an input matrix and `y` is its label vector. Projects are
rows and features are columns. `.to_numpy(float)` converts a pandas table into
numbers scikit-learn can use.

### `StandardScaler().fit(Xtr)`

For each feature, the scaler learns a training mean `mu` and standard deviation
`sigma`, then transforms values as:

```text
z = (x - mu) / sigma
```

It fits only on training data. Calling `fit` on validation/test data would allow
those sets to influence preprocessing. `.transform` applies learned values only.

### Logistic regression

The model computes a weighted sum then applies a sigmoid:

```text
logit = w_1 x_1 + ... + w_d x_d + b
p = 1 / (1 + exp(-logit))
```

`max_iter=2000` lets the optimiser converge. `class_weight='balanced'` gives the
less frequent class more influence if the classes are imbalanced.

### `fit(...)` and binary cross-entropy

`fit` learns weights that minimise:

```text
loss = -[y log(p) + (1-y) log(1-p)]
```

This strongly penalises being confident and wrong.

### `predict_proba(... )[:, 1]`

The output has probability for class 0 and class 1. `[:, 1]` means all rows,
second column: the predicted probability of success. AUC uses these scores rather
than fixed 0/1 predictions.

### Printed AUC

The `f'...'` strings are formatted strings; `:.3f` prints three decimals. Use
validation AUC while developing. Test AUC belongs only in the final result.

## 3. EDA notebook, line by line

### Imports, seed, and paths

`Path`, `pandas`, `matplotlib`, `seaborn`, and `PIL.Image` handle locations,
tables, charts, chart style, and PNGs. `RANDOM_SEED = 42` makes the chosen sample
repeatable. `PROJECT_ROOT`, `DATA_DIR`, `CSV_PATH`, and `FACES_DIR` build each
file location clearly. The two `assert` lines stop the notebook early if the
dataset was not extracted where expected.

### Loading and preview

`pd.read_csv` loads the table; `len(df)` counts rows; `len(df.columns)` counts
fields; `df.head()` displays five examples; `df.dtypes` checks data types. These
are the first safeguards against reading the wrong file.

### Target and leakage list

`TARGET = 'is_successful'` gives the label one visible name. The following
assertion confirms it exists. `OUTCOME_COLUMNS` records every known
post-campaign field, and the list comprehension keeps only fields actually
present in this dataset version.

### Split summary

`groupby('split')[TARGET].agg(projects='size', success_rate='mean')` separates
the table by split. `size` counts rows. Since labels are 0/1, their mean equals
the successful-project fraction. `.reindex` fixes display order. The assertion
checks the expected 1,684 / 361 / 361 split.

### Missingness and feature lists

`df.isna().sum()` counts missing values. Dividing by dataset length produces a
percentage. The numeric/categorical lists document Task 1 inputs. `describe()`
produces count, mean, standard deviation, quartiles, minimum, maximum;
`value_counts()` counts categories. These outputs determine later imputation and
one-hot encoding choices.

### Target chart

`sns.countplot` draws one bar per target class. `ax.bar_label` writes counts on
the bars. The graph checks class balance before we choose a training loss.

### Image check and grid

`map(lambda project_id: ...)` turns every ID into its expected PNG path. A second
map tests `.exists()`. The assertion prevents a silent mismatch between table and
images. `query("split == 'train'")` limits the sample to training examples.
`sample(..., random_state=RANDOM_SEED)` draws the same nine projects each run.

`plt.subplots(3, 3)` creates nine image axes. `Image.open` loads each PNG;
`convert('RGB')` guarantees three colour channels; `imshow` displays it;
`set_title` adds the outcome/category; `axis('off')` removes irrelevant ticks.

## 4. Choosing models deliberately

### Structured data: MLP

One-hot encoding changes a category into 0/1 indicator columns. A small MLP can
learn nonlinear combinations:

```text
h = ReLU(W_1 x + b_1)
logit = W_2 h + b_2
p = sigmoid(logit)
```

We start small and compare with logistic regression. Extra layers are useful only
when validation AUC improves.

### Text: TF-IDF before a Transformer

TF-IDF weights words that are frequent in one document but uncommon across all
documents:

```text
tfidf(term, document) = term_frequency * log(N / document_frequency)
```

It is strong and inspectable on small data. BERT understands word order and
context but has only 1,684 training examples here, so fine-tuning can overfit.
We first master TF-IDF, then add BERT only with early stopping and a small rate.

### Images: transfer learning

A CNN applies small learned filters across pixels, then stacks nonlinear layers
to represent patterns. Training many filters from scratch with 1,684 images can
overfit. FaceNet already converts faces into a 512-number embedding `e`; we can
freeze it and train only:

```text
p = sigmoid(w^T e + b)
```

Comparing it with a small scratch CNN tests whether face-specific pretraining
provides useful transferable representation.

## 5. Next lesson

We first adapt and run `starter_notebook.py`, then execute the EDA notebook. Do
not create the MLP until you can explain the split, standardisation, and ROC-AUC.
