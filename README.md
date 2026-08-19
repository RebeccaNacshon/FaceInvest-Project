# FaceInvest

## Can project signals predict Kickstarter success?

FaceInvest is a multimodal machine-learning project that studies whether a
Technology Kickstarter campaign will reach its funding goal. It brings together
three sources of information available before the outcome:

- **Structured signals** — funding goal, campaign duration, category, country,
  and project metadata.
- **Language signals** — the campaign title and short description.
- **Visual signals** — the creator's public profile face crop.

The project evaluates each source separately before considering a combined
model. This makes the results interpretable: we can measure what each modality
contributes rather than hiding everything inside one opaque score.

## Research question

> How accurately can pre-launch structured information, project text, and
> creator-profile imagery rank Kickstarter Technology projects by their chance
> of funding successfully?

The output is a probability between 0 and 1. The main metric is **ROC-AUC**,
which tests whether successful projects generally receive higher scores than
unsuccessful projects.

## Project design

| Experiment | Input | Candidate approach | Value |
|---|---|---|---|
| Structured baseline | Numeric + categorical fields | MLP | Transparent benchmark |
| Language model | Title + blurb | TF-IDF + MLP, then Transformer if justified | Measures language signal |
| Vision model | Face crop only | Small CNN vs pretrained face embedding | Tests transfer learning |
| Multimodal extension | All modalities | Late-fusion model | Tests complementarity |

## Responsible use

This is an educational analysis, not a funding, hiring, or assessment system.
Face-derived predictions can reflect historic and social bias and must never be
used to judge an individual. Public sharing of supplied images must comply with
the course/data licence; use a private repository if permission is uncertain.

## Repository guide

```text
faceinvest/
├── data/raw/                 # Source spreadsheet, splits, and face crops
├── notebooks/
│   ├── starter_notebook.py   # Minimal supplied baseline
│   └── 01_data_setup_and_eda.ipynb
├── docs/
│   └── faceinvest_learning_guide.pdf
├── requirements.txt
└── README.md
```

## Start locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python notebooks/starter_notebook.py
```

Open the EDA notebook after installing packages:

```bash
jupyter notebook notebooks/01_data_setup_and_eda.ipynb
```

The companion learning guide explains the starter file, the EDA notebook, the
classification mathematics, and the reasoning behind model selection. We will
add the next model only after understanding its prior step.

## Data-safety rule

Never use the target or post-campaign results as model inputs. This includes
`is_successful`, pledged amount, percentage funded, and backer count. Using
them would leak the answer and invalidate the result.
