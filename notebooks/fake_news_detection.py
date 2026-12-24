"""Python source export for `fake-news-detection.ipynb`."""


# %% Code cell 1
# Install notebook dependencies with: %pip install pandas seaborn matplotlib scikit-learn wordcloud


# %% Code cell 2
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, RocCurveDisplay
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


# %% Code cell 4
DATA_DIR = Path("data")
if not DATA_DIR.exists():
    DATA_DIR = Path("../data")

fake_path = DATA_DIR / "Fake.csv"
real_path = DATA_DIR / "True.csv"
if not fake_path.is_file() or not real_path.is_file():
    raise FileNotFoundError(
        "Download and extract the Kaggle dataset so data/Fake.csv and data/True.csv exist."
    )

real = pd.read_csv(real_path)
fake = pd.read_csv(fake_path)
fake["Label"], real["Label"] = "F", "T"
data = pd.concat([fake, real], ignore_index=True)
data.head()
data.info()
data.isna().sum()


# %% Code cell 5
sns.countplot(x='Label',data=data,palette='Blues')
plt.title('Distribution Of Target',fontsize=20)
plt.xlabel('Target',fontsize=20)
plt.ylabel('Count',fontsize=20)
plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.show()


# %% Code cell 6
data.subject.value_counts()
plt.figure(figsize=(7,7))
plt.pie(x = data['subject'].value_counts() ,autopct='%1.2f%%' ,labels=data['subject'].value_counts().index)
plt.title('the Ratio of News Subject',fontsize=20)
plt.show()


# %% Code cell 8
counts = data.groupby(['subject', 'Label']).size().unstack(fill_value=0)
plt.figure(figsize=(8,5))
counts.plot(kind='bar', stacked=True, colormap="winter", ax=plt.gca())
plt.title('News Subject Frequency for Label', fontsize=20)
plt.xlabel('Subject', fontsize=20)
plt.ylabel('Frequency', fontsize=20)
plt.grid(True, axis="y")
plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.show()


# %% Code cell 10
def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r"@\w+", "", str(text))
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

data["text_lower"] = data["text"].apply(clean_text)
data["title_lower"] = data["title"].apply(clean_text)
data["text_tokens"] = data["text_lower"].apply(str.split)
data["title_tokens"] = data["title_lower"].apply(str.split)


# %% Code cell 11
custom_stop_words = ENGLISH_STOP_WORDS.union({
    "s", "t", "m", "re", "ll", "ve", "d", "couldn", "wouldn", "shouldn",
    "doesn", "isn", "aren", "wasn", "weren"
})

def remove_stop_words(tokens):
    return [word for word in tokens if word not in custom_stop_words]

data["text_clean"] = data["text_tokens"].apply(remove_stop_words)
data["title_clean"] = data["title_tokens"].apply(remove_stop_words)
data["Target"] = data["Label"].map({"F": 0, "T": 1})


# %% Code cell 12
data[["title", "title_lower", "title_tokens", "title_clean", "text", "text_lower", "text_tokens", "text_clean"]]


# %% Code cell 13
from collections import Counter
all_tokens = [token for tokens in data['text_clean'] for token in tokens]
token_counts = Counter(all_tokens)
common_tokens = token_counts.most_common(20)  # Limiting to top 20
tokens, frequencies = zip(*common_tokens)
plt.figure(figsize=(12, 6))
sns.barplot(x=list(frequencies), y=list(tokens), palette='husl')  # Changed palette
plt.title('Top 20 Most Common Tokens in News', fontsize=16)
plt.xlabel('Frequency', fontsize=14)
plt.ylabel('Tokens', fontsize=14)
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.grid(False)
plt.show()


# %% Code cell 14
real_text = " ".join(data.loc[data["Label"] == "T", "title_lower"]) + " " + " ".join(data.loc[data["Label"] == "T", "text_lower"])
real_wordcloud = WordCloud(width=800, height=400, background_color="white").generate(real_text)
plt.figure(figsize=(10, 5))
plt.imshow(real_wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Frequent Words in Real News")
plt.show()

fake_text = " ".join(data.loc[data["Label"] == "F", "title_lower"]) + " " + " ".join(data.loc[data["Label"] == "F", "text_lower"])
fake_wordcloud = WordCloud(width=800, height=400, background_color="black").generate(fake_text)
plt.figure(figsize=(10, 5))
plt.imshow(fake_wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Frequent Words in Fake News")
plt.show()


# %% Code cell 15
#Output


# %% Code cell 16
data["Target"].value_counts().rename(index={0: "Fake (0)", 1: "Real (1)"})


# %% Code cell 18
text = data["text_clean"].apply(" ".join)
y = data["Target"]
X_train_text, X_test_text, y_train, y_test = train_test_split(
    text, y, test_size=0.15, shuffle=True, random_state=44, stratify=y
)

vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)


# %% Code cell 19
NB = MultinomialNB()
NB.fit(X_train, y_train)
NB_y_pred = NB.predict(X_test)
evaluation = classification_report(y_test, NB_y_pred, labels=[0, 1], target_names=["Fake", "Real"], zero_division=0)
print(f"Naive Bayes:\n{evaluation}")
print("-" * 30)

LR = LogisticRegression()
LR.fit(X_train, y_train)
LR_y_pred = LR.predict(X_test)
evaluation = classification_report(y_test, LR_y_pred, labels=[0, 1], target_names=["Fake", "Real"], zero_division=0)
print(f"Logistic regression:\n{evaluation}")
print("-" * 30)

Svm = LinearSVC()
Svm.fit(X_train, y_train)
Svm_y_pred = Svm.predict(X_test)
evaluation = classification_report(y_test, Svm_y_pred, labels=[0, 1], target_names=["Fake", "Real"], zero_division=0)
print(f"Support Vector Machine:\n{evaluation}")
print("-" * 30)


# %% Code cell 20
conf_matrix = confusion_matrix(y_test, LR_y_pred)

plt.figure(figsize=(10, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='crest', cbar=False)
plt.title('Confusion Matrix - Logestic regression')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()

conf_matrix = confusion_matrix(y_test, NB_y_pred)

plt.figure(figsize=(10, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='crest', cbar=False)
plt.title('Confusion Matrix - Naive')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()

conf_matrix = confusion_matrix(y_test, Svm_y_pred)

plt.figure(figsize=(10, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='crest', cbar=False)
plt.title('Confusion Matrix - SVC')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()


# %% Code cell 21
classifiers = [
    ('Naive Bayes', NB),
    ('Logistic Regression', LR),
    ('Linear SVM', Svm)
]
plt.figure(figsize=(8, 6))  # Bigger figure
ax = plt.gca()
for name, model in classifiers:
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name, alpha=0.8, lw=2)
plt.plot([0, 1], [0, 1], 'k--', label='Chance', lw=2)
plt.title("ROC Curve Comparison", fontsize=14, fontweight='bold')
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
