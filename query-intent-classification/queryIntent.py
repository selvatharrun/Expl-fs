from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

class IntentClassifier:
    def __init__(self):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1,2),
                stop_words="english",
                lowercase=True
            )),
            ("clf", MultinomialNB())
        ])

    def train(self, X, y):
        self.pipeline.fit(X, y)

    def predict(self, query):
        return self.pipeline.predict([query])[0]

    def predict_with_confidence(self, query):
        probs = self.pipeline.predict_proba([query])[0]
        intent = self.pipeline.classes_[probs.argmax()]
        confidence = probs.max()
        return intent, confidence
