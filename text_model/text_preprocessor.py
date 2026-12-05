
import re
import unicodedata


def clean_text(text):

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text


def split_sentences(text):

    text = clean_text(text)

    if not text:
        return []

    # Split text at sentence-ending punctuation
    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def preprocess_text(text):

    cleaned_text = clean_text(text)

    sentences = split_sentences(cleaned_text)

    return {
        "original_text": text,
        "cleaned_text": cleaned_text,
        "sentences": sentences,
        "word_count": len(cleaned_text.split()),
        "sentence_count": len(sentences)
    }


if __name__ == "__main__":

    print("=" * 50)
    print("TruthLens AI - Text Preprocessing")
    print("=" * 50)

    sample_text = """
    Breaking News!!! <b>Important update</b>
    This video claims that a major event happened yesterday.
    Is this information accurate?
    """

    result = preprocess_text(sample_text)

    print("\nCleaned Text:")
    print(result["cleaned_text"])

    print("\nExtracted Sentences:")

    for index, sentence in enumerate(
        result["sentences"], start=1
    ):
        print(f"{index}. {sentence}")

    print("\nText Statistics")
    print("Word count:", result["word_count"])
    print("Sentence count:", result["sentence_count"])

    print("\nText preprocessing module initialized successfully!")
