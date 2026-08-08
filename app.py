import streamlit as st
import re
import string
import joblib


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="centered"
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

MODEL_PATH = "models/spam_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


# ============================================================
# TEXT CLEANING FUNCTION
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
# PREDICTION FUNCTION
# ============================================================

def predict_email(email):

    cleaned_email = clean_text(email)

    # Convert email into TF-IDF features
    email_vector = vectorizer.transform(
        [cleaned_email]
    )

    # Make prediction
    prediction = model.predict(
        email_vector
    )[0]

    # Get prediction probabilities
    probabilities = model.predict_proba(
        email_vector
    )[0]

    if prediction == 1:

        result = "SPAM"
        confidence = probabilities[1] * 100

    else:

        result = "NOT SPAM"
        confidence = probabilities[0] * 100

    return result, confidence


# ============================================================
# TITLE
# ============================================================

st.title("📧 Spam Email Detector")

st.write(
    "Machine Learning based Spam Email Classification"
)


# ============================================================
# MODEL INFORMATION
# ============================================================

with st.expander("ℹ️ Model Information"):

    st.write("**Algorithm:** Multinomial Naive Bayes")
    st.write("**Feature Extraction:** TF-IDF")
    st.write("**Accuracy:** 98.51%")
    st.write("**Precision:** 98.49%")
    st.write("**Recall:** 95.26%")
    st.write("**F1-Score:** 96.85%")


# ============================================================
# EMAIL INPUT
# ============================================================

st.subheader("Enter Email Content")

email = st.text_area(
    "Paste the email message below:",
    height=250,
    placeholder=(
        "Example:\n\n"
        "Congratulations! You have won a free prize. "
        "Click here to claim your reward."
    )
)


# ============================================================
# CHECK EMAIL BUTTON
# ============================================================

if st.button(
    "🔍 CHECK EMAIL",
    use_container_width=True
):

    if email.strip() == "":

        st.warning(
            "⚠️ Please enter an email message."
        )

    else:

        result, confidence = predict_email(email)


        # ====================================================
        # RESULT
        # ====================================================

        st.subheader("Classification Result")


        if result == "SPAM":

            st.error(
                "🚨 SPAM EMAIL DETECTED"
            )

        else:

            st.success(
                "✅ THIS EMAIL IS NOT SPAM"
            )


        # ====================================================
        # CONFIDENCE
        # ====================================================

        st.write(
            f"**Prediction:** {result}"
        )

        st.write(
            f"**Confidence:** {confidence:.2f}%"
        )

        st.progress(
            int(confidence)
        )


        # ====================================================
        # CONSOLE-STYLE OUTPUT
        # ====================================================

        st.subheader("Console Output")

        st.code(
            f"""
==================================================
SPAM EMAIL DETECTION
==================================================

Email Status : {result}
Confidence   : {confidence:.2f}%

Model        : Multinomial Naive Bayes
Features     : TF-IDF

==================================================
Prediction completed successfully.
==================================================
""",
            language="text"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Spam Email Detection using Machine Learning"
)
