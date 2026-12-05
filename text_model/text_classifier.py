
import re
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


sys.path.append(str(Path(__file__).resolve().parent.parent))


class TruthLensTextClassifier:

    def __init__(self):

        self.model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    stop_words="english"
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced"
                )
            )
        ])

        self.is_trained = False

    def train(self, texts, labels):

        if len(texts) != len(labels):
            raise ValueError("Texts and labels must have equal lengths.")

        if len(set(labels)) < 2:
            raise ValueError("Training requires at least two classes.")

        self.model.fit(texts, labels)

        self.is_trained = True

    def predict(self, text):

        if not self.is_trained:
            raise RuntimeError("Train the model before making predictions.")

        prediction = self.model.predict([text])[0]

        probabilities = self.model.predict_proba([text])[0]

        return {
            "prediction": int(prediction),
            "class_name": (
                "Potentially Misleading"
                if prediction == 1
                else "No Misleading Pattern Detected"
            ),
            "confidence": float(max(probabilities))
        }


if __name__ == "__main__":

    print("=" * 50)
    print("TruthLens AI - Text Classifier")
    print("=" * 50)

    # Temporary demonstration data ONLY.
    # These examples are not a real training dataset.

    sample_texts = [
        "The government released its annual economic report.",
        "The official weather department issued a rain warning.",
        "Scientists published a new research paper.",
        "BREAKING! Share this immediately before it gets deleted!",
        "A shocking secret that nobody wants you to know!",
        "Click now to discover the unbelievable hidden truth!"
    ]

    sample_labels = [
        0, 0, 0,
        1, 1, 1
    ]

    classifier = TruthLensTextClassifier()

    classifier.train(sample_texts, sample_labels)

    test_text = "BREAKING! Share this shocking news immediately!"

    result = classifier.predict(test_text)

    print("\nTest Text:")
    print(test_text)

    print("\nPrediction:")
    print("Class:", result["class_name"])
    print("Confidence:", round(result["confidence"], 4))

    print("\nText classifier initialized successfully!")
