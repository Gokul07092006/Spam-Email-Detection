import pandas as pd
import re
import string
import matplotlib.pyplot as plt


# ============================================================
# 1. LOAD DATASET
# ============================================================

DATASET_PATH = "dataset/spam.csv"

df = pd.read_csv(DATASET_PATH)

print("=" * 60)
print("SPAM EMAIL DETECTION - DATA PREPROCESSING")
print("=" * 60)

print("\nDataset loaded successfully!")


# ============================================================
# 2. DISPLAY BASIC DATASET INFORMATION
# ============================================================

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())


# ============================================================
# 3. CHECK MISSING VALUES
# ============================================================

print("\nMissing Values:")
print(df.isnull().sum())


# ============================================================
# 4. REMOVE MISSING VALUES
# ============================================================

df = df.dropna(subset=["text", "spam"])

print("\nShape after removing missing values:")
print(df.shape)


# ============================================================
# 5. REMOVE DUPLICATE EMAILS
# ============================================================

before_duplicates = len(df)

df = df.drop_duplicates()

after_duplicates = len(df)

print("\nDuplicate emails removed:",
      before_duplicates - after_duplicates)

print("Dataset shape after removing duplicates:")
print(df.shape)


# ============================================================
# 6. TEXT CLEANING FUNCTION
# ============================================================

def clean_text(text):
    """
    Clean email text before machine learning.

    Steps:
    1. Convert text to lowercase
    2. Remove URLs
    3. Remove email addresses
    4. Remove numbers
    5. Remove punctuation
    6. Remove extra spaces
    """

    # Convert to string
    text = str(text)

    # Convert to lowercase
    text = text.lower()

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
# 7. APPLY TEXT CLEANING
# ============================================================

df["cleaned_text"] = df["text"].apply(clean_text)


# ============================================================
# 8. DISPLAY ORIGINAL AND CLEANED TEXT
# ============================================================

print("\n" + "=" * 60)
print("ORIGINAL VS CLEANED EMAIL TEXT")
print("=" * 60)

print(
    df[["text", "cleaned_text"]]
    .head(10)
    .to_string(index=False)
)


# ============================================================
# 9. CHECK CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)

print(df["spam"].value_counts())


# ============================================================
# 10. DISPLAY CLASS MEANING
# ============================================================

print("\nClass Labels:")

print("0 = Not Spam")
print("1 = Spam")


# ============================================================
# 11. CREATE SPAM / NOT SPAM BAR CHART
# ============================================================

counts = df["spam"].value_counts().sort_index()

plt.figure(figsize=(7, 5))

plt.bar(
    ["Not Spam", "Spam"],
    [
        counts.get(0, 0),
        counts.get(1, 0)
    ]
)

plt.title("Spam vs Not Spam Emails")
plt.xlabel("Email Category")
plt.ylabel("Number of Emails")

plt.tight_layout()

# Save graph for project report
plt.savefig(
    "screenshots/dataset_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 12. FINAL DATASET INFORMATION
# ============================================================

print("\n" + "=" * 60)
print("FINAL PREPROCESSED DATASET")
print("=" * 60)

print("Number of emails:", len(df))

print("Number of columns:", len(df.columns))

print("\nFinal columns:")
print(df.columns.tolist())


# ============================================================
# 13. SAVE PREPROCESSED DATASET
# ============================================================

output_path = "dataset/cleaned_spam.csv"

df.to_csv(
    output_path,
    index=False
)

print("\nCleaned dataset saved successfully!")
print("Saved to:", output_path)

print("\nPreprocessing completed successfully!")
print("=" * 60)