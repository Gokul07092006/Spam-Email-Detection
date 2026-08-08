import re
import string
import joblib


# ============================================================
# 1. LOAD TRAINED MODEL AND TF-IDF VECTORIZER
# ============================================================

MODEL_PATH = "models/spam_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

print("Model loaded successfully!")
print("TF-IDF vectorizer loaded successfully!")


# ============================================================
# 2. TEXT CLEANING FUNCTION
# ============================================================

def clean_text(text):

    # Convert to lowercase
    text = str(text).lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    # Remove email addresses
    text = re.sub(
        r"\S+@\S+",
        "",
        text
    )

    # Remove numbers
    text = re.sub(
        r"\d+",
        "",
        text
    )

    # Remove punctuation
    text = text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation
        )
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# 3. PREDICTION FUNCTION
# ============================================================

def predict_email(email):

    # Clean email
    cleaned_email = clean_text(email)

    # Convert text into TF-IDF features
    email_vector = vectorizer.transform(
        [cleaned_email]
    )

    # Predict
    prediction = model.predict(
        email_vector
    )[0]

    # Get probability
    probability = model.predict_proba(
        email_vector
    )[0]

    if prediction == 1:
        result = "SPAM"
        confidence = probability[1] * 100
    else:
        result = "NOT SPAM"
        confidence = probability[0] * 100

    return result, confidence


# ============================================================
# 4. TEST EMAIL
# ============================================================

email = input(
    "\nEnter an email message to check:\n"
)

result, confidence = predict_email(email)


# ============================================================
# 5. DISPLAY RESULT
# ============================================================

print("\n" + "=" * 50)
print("EMAIL CLASSIFICATION RESULT")
print("=" * 50)

print("Prediction :", result)
print(f"Confidence : {confidence:.2f}%")

print("=" * 50)