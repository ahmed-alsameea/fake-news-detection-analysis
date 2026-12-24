# Fake News Detection Analysis

This project explores a labeled fake/real news dataset and compares three text-classification models: Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Classification. The notebook includes basic dataset exploration, text cleaning, TF-IDF features, classification reports, confusion matrices, and ROC curves.

## Dataset

The dataset is from Kaggle: [Fake News Detection Datasets](https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets/data).

Download and extract the dataset locally. The analysis expects these files under `data/`:

```text
data/
├── Fake.csv
└── True.csv
```

The CSV files are not included in this repository. Dataset labels are assigned as `0 = fake` and `1 = real` for modeling.

## Project structure

```text
fake-news-detection-analysis/
├── README.md
├── .gitignore
└── notebooks/
    ├── fake-news-detection.ipynb
    └── fake_news_detection.py
```

The Python file is a source export of the notebook's code cells, with notebook output removed. It can be run from the project root after installing the dependencies and placing the dataset files in `data/`.

## Run locally

Use Python 3.9 or newer. From the repository root:

```bash
python -m pip install pandas matplotlib seaborn scikit-learn wordcloud jupyter
jupyter lab
```

Open `notebooks/fake-news-detection.ipynb` and run the cells in order. Alternatively, run the source export:

```bash
python notebooks/fake_news_detection.py
```

## Workflow

1. Load and combine the fake and real CSV files.
2. Explore label and subject distributions.
3. Normalize article titles and text, tokenize them, and remove English stop words.
4. Split the data into stratified training and test sets.
5. Fit TF-IDF features on the training set and compare Naive Bayes, Logistic Regression, and Linear SVM.
6. Review classification reports, confusion matrices, and ROC curves.

## Interpretation and limitations

These models learn patterns in this particular labeled dataset; they do not establish whether an article is true or false. Results can be affected by dataset labeling, source and time-period bias, duplicates, and differences between this dataset and current news. Treat the scores as an educational experiment, not as a fact-checking system.
