import pandas as pd
import nltk
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

nltk.download("stopwords")
stop_words = set(nltk.corpus.stopwords.words("english"))

def rem_punct(txt):
    txt = txt.lower()
    txt = re.sub(r"[\n\t]+", " ", txt)
    txt = re.sub(r"[^\w\s]+", "", txt)
    return txt.strip()

def rem_stop(txt):
    return " ".join([w for w in txt.split() if w not in stop_words])

df = pd.read_csv("data/train.csv")  # keep dataset path relative
df = df.drop(["id", "author"], axis=1).dropna().reset_index(drop=True)

X = df["text"].apply(rem_punct).apply(rem_stop)
y = df["label"]

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

tfidf = TfidfVectorizer()
xt_train = tfidf.fit_transform(x_train)
xt_test = tfidf.transform(x_test)

clf = DecisionTreeClassifier(random_state=42)
clf.fit(xt_train, y_train)
pred = clf.predict(xt_test)

print("Accuracy:", accuracy_score(y_test, pred))
