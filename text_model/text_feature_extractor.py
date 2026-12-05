import sys
import re
import string

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from text_model.text_preprocessor import clean_text
import re
import string

from text_model.text_preprocessor import clean_text


def extract_text_features(text):

    cleaned_text = clean_text(text)

    words = re.findall(r"\b\w+\b", cleaned_text)
    sentences = re.split(r"[.!?]+", cleaned_text)

    words = [word for word in words if word.strip()]
    sentences = [sentence for sentence in sentences if sentence.strip()]

    word_count = len(words)
    sentence_count = len(sentences)

    uppercase_words = [
        word for word in words
        if word.isupper() and len(word) > 1
    ]

    features = {

        "word_count": word_count,

        "sentence_count": sentence_count,

        "average_word_length": (
            sum(len(word) for word in words) / word_count
            if word_count else 0
        ),

        "exclamation_count": cleaned_text.count("!"),

        "question_count": cleaned_text.count("?"),

        "comma_count": cleaned_text.count(","),

        "uppercase_word_count": len(uppercase_words),

        "digit_count": sum(char.isdigit() for char in cleaned_text),

        "url_count": len(
            re.findall(r"https?://\S+|www\.\S+", cleaned_text)
        ),

        "hashtag_count": len(
            re.findall(r"#\w+", cleaned_text)
        ),

        "mention_count": len(
            re.findall(r"@\w+", cleaned_text)
        ),

        "punctuation_count": sum(
            char in string.punctuation
            for char in cleaned_text
        )
    }

    return features


if __name__ == "__main__":

    print("=" * 50)
    print("TruthLens AI - Text Feature Extraction")
    print("=" * 50)

    sample_text = (
        "BREAKING NEWS!!! Is this information TRUE? "
        "Read more at https://example.com #news @source"
    )

    features = extract_text_features(sample_text)

    print("\nSample Text:")
    print(sample_text)

    print("\nExtracted Features:")

    for feature, value in features.items():
        print(f"{feature}: {value}")

    print("\nText feature extraction completed successfully!")
