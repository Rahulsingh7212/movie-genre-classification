# ============================================================
# TASK 1: MOVIE GENRE CLASSIFICATION
# Complete Implementation - From Zero to Deployment
# ============================================================

# -------------------- IMPORTS --------------------
import pandas as pd
import numpy as np
import re
import string
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

import joblib  # For saving/loading models

warnings.filterwarnings("ignore")

# Download NLTK data
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

print("=" * 60)
print("   MOVIE GENRE CLASSIFICATION")
print("=" * 60)


# ============================================================
# STEP 1: LOAD THE DATASET
# ============================================================
print("\n[STEP 1] Loading Dataset...")

# The dataset uses ' ::: ' as separator
train_data = pd.read_csv(
    "data/train_data.txt",
    sep=":::",
    names=["ID", "Title", "Genre", "Description"],
    engine="python",
)

test_data = pd.read_csv(
    "data/test_data.txt",
    sep=":::",
    names=["ID", "Title", "Description"],
    engine="python",
)

test_solution = pd.read_csv(
    "data/test_data_solution.txt",
    sep=":::",
    names=["ID", "Title", "Genre", "Description"],
    engine="python",
)

print(f"Training samples  : {train_data.shape[0]}")
print(f"Test samples      : {test_data.shape[0]}")
print(f"Number of Genres  : {train_data['Genre'].nunique()}")
print(f"\nGenres: {sorted(train_data['Genre'].unique())}")


# ============================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\n[STEP 2] Exploratory Data Analysis...")

# 2a. Display first few rows
print("\n--- First 5 rows of Training Data ---")
print(train_data.head())

# 2b. Check for missing values
print("\n--- Missing Values ---")
print(train_data.isnull().sum())

# 2c. Genre Distribution
genre_counts = train_data["Genre"].value_counts()
print("\n--- Genre Distribution ---")
print(genre_counts)

# 2d. Plot Genre Distribution
plt.figure(figsize=(14, 6))
sns.barplot(x=genre_counts.values, y=genre_counts.index, palette="viridis")
plt.title("Genre Distribution in Training Data", fontsize=16)
plt.xlabel("Number of Movies", fontsize=12)
plt.ylabel("Genre", fontsize=12)
plt.tight_layout()
plt.savefig("genre_distribution.png", dpi=150)
plt.show()
print("Saved: genre_distribution.png")

# 2e. Description length analysis
train_data["desc_length"] = train_data["Description"].astype(str).apply(len)
train_data["word_count"] = (
    train_data["Description"].astype(str).apply(lambda x: len(x.split()))
)

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
train_data["desc_length"].hist(bins=50, color="steelblue", edgecolor="black")
plt.title("Distribution of Description Length (chars)")
plt.xlabel("Character Count")
plt.ylabel("Frequency")

plt.subplot(1, 2, 2)
train_data["word_count"].hist(bins=50, color="coral", edgecolor="black")
plt.title("Distribution of Word Count")
plt.xlabel("Word Count")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("text_length_distribution.png", dpi=150)
plt.show()
print("Saved: text_length_distribution.png")


# ============================================================
# STEP 3: TEXT PREPROCESSING
# ============================================================
print("\n[STEP 3] Text Preprocessing...")

# Initialize
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """
    Complete text cleaning pipeline:
    1. Lowercase
    2. Remove URLs
    3. Remove HTML tags
    4. Remove punctuation & special characters
    5. Remove numbers
    6. Remove stopwords
    7. Lemmatize
    8. Remove extra whitespace
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Tokenize
    words = text.split()

    # Remove stopwords and lemmatize
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(words)


# Apply cleaning to training data
print("Cleaning training data...")
train_data["Clean_Description"] = train_data["Description"].apply(clean_text)

# Apply cleaning to test data
print("Cleaning test data...")
test_data["Clean_Description"] = test_data["Description"].apply(clean_text)
test_solution["Clean_Description"] = test_solution["Description"].apply(clean_text)

print("Text preprocessing completed!")
print(f"\nSample - Original:\n{train_data['Description'].iloc[0][:200]}")
print(f"\nSample - Cleaned:\n{train_data['Clean_Description'].iloc[0][:200]}")


# ============================================================
# STEP 4: FEATURE EXTRACTION (TF-IDF)
# ============================================================
print("\n[STEP 4] Feature Extraction using TF-IDF...")

# Prepare data
X_train_text = train_data["Clean_Description"]
y_train = train_data["Genre"]

X_test_text = test_solution["Clean_Description"]
y_test = test_solution["Genre"]

# Also split training data for validation
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_text, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# TF-IDF Vectorizer
tfidf = TfidfVectorizer(
    max_features=50000,       # Top 50K features
    ngram_range=(1, 2),       # Unigrams + Bigrams
    min_df=2,                 # Minimum document frequency
    max_df=0.95,              # Maximum document frequency
    sublinear_tf=True,        # Apply sublinear TF scaling
)

# Fit on training, transform both
print("Fitting TF-IDF vectorizer...")
X_tr_tfidf = tfidf.fit_transform(X_tr)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test_text)

print(f"TF-IDF Matrix Shape (Train): {X_tr_tfidf.shape}")
print(f"TF-IDF Matrix Shape (Val)  : {X_val_tfidf.shape}")
print(f"TF-IDF Matrix Shape (Test) : {X_test_tfidf.shape}")
print(f"Vocabulary Size            : {len(tfidf.vocabulary_)}")


# ============================================================
# STEP 5: MODEL TRAINING & EVALUATION
# ============================================================
print("\n[STEP 5] Model Training & Evaluation...")
print("=" * 60)

results = {}


# ----- MODEL 1: MULTINOMIAL NAIVE BAYES -----
print("\n--- Model 1: Multinomial Naive Bayes ---")
nb_model = MultinomialNB(alpha=0.1)
nb_model.fit(X_tr_tfidf, y_tr)

# Validation accuracy
nb_val_pred = nb_model.predict(X_val_tfidf)
nb_val_acc = accuracy_score(y_val, nb_val_pred)
print(f"Validation Accuracy: {nb_val_acc:.4f} ({nb_val_acc*100:.2f}%)")

# Test accuracy
nb_test_pred = nb_model.predict(X_test_tfidf)
nb_test_acc = accuracy_score(y_test, nb_test_pred)
print(f"Test Accuracy     : {nb_test_acc:.4f} ({nb_test_acc*100:.2f}%)")

results["Naive Bayes"] = {
    "val_acc": nb_val_acc,
    "test_acc": nb_test_acc,
    "model": nb_model,
}

print("\nClassification Report (Test):")
print(classification_report(y_test, nb_test_pred))


# ----- MODEL 2: LOGISTIC REGRESSION -----
print("\n--- Model 2: Logistic Regression ---")
lr_model = LogisticRegression(
    C=1.0,
    max_iter=1000,
    solver="lbfgs",
    n_jobs=-1,
    random_state=42,
)
lr_model.fit(X_tr_tfidf, y_tr)

# Validation accuracy
lr_val_pred = lr_model.predict(X_val_tfidf)
lr_val_acc = accuracy_score(y_val, lr_val_pred)
print(f"Validation Accuracy: {lr_val_acc:.4f} ({lr_val_acc*100:.2f}%)")

# Test accuracy
lr_test_pred = lr_model.predict(X_test_tfidf)
lr_test_acc = accuracy_score(y_test, lr_test_pred)
print(f"Test Accuracy     : {lr_test_acc:.4f} ({lr_test_acc*100:.2f}%)")

results["Logistic Regression"] = {
    "val_acc": lr_val_acc,
    "test_acc": lr_test_acc,
    "model": lr_model,
}

print("\nClassification Report (Test):")
print(classification_report(y_test, lr_test_pred))


# ----- MODEL 3: SUPPORT VECTOR MACHINE (LinearSVC) -----
print("\n--- Model 3: Support Vector Machine (LinearSVC) ---")
svm_model = LinearSVC(
    C=1.0,
    max_iter=2000,
    random_state=42,
)
svm_model.fit(X_tr_tfidf, y_tr)

# Validation accuracy
svm_val_pred = svm_model.predict(X_val_tfidf)
svm_val_acc = accuracy_score(y_val, svm_val_pred)
print(f"Validation Accuracy: {svm_val_acc:.4f} ({svm_val_acc*100:.2f}%)")

# Test accuracy
svm_test_pred = svm_model.predict(X_test_tfidf)
svm_test_acc = accuracy_score(y_test, svm_test_pred)
print(f"Test Accuracy     : {svm_test_acc:.4f} ({svm_test_acc*100:.2f}%)")

results["SVM (LinearSVC)"] = {
    "val_acc": svm_val_acc,
    "test_acc": svm_test_acc,
    "model": svm_model,
}

print("\nClassification Report (Test):")
print(classification_report(y_test, svm_test_pred))


# ============================================================
# STEP 6: MODEL COMPARISON
# ============================================================
print("\n[STEP 6] Model Comparison...")
print("=" * 60)

comparison_df = pd.DataFrame(
    {
        "Model": list(results.keys()),
        "Validation Accuracy": [r["val_acc"] for r in results.values()],
        "Test Accuracy": [r["test_acc"] for r in results.values()],
    }
)
comparison_df = comparison_df.sort_values("Test Accuracy", ascending=False)
print("\n", comparison_df.to_string(index=False))

# Plot comparison
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(comparison_df))
width = 0.35
bars1 = ax.bar(
    x - width / 2,
    comparison_df["Validation Accuracy"],
    width,
    label="Validation",
    color="steelblue",
)
bars2 = ax.bar(
    x + width / 2,
    comparison_df["Test Accuracy"],
    width,
    label="Test",
    color="coral",
)
ax.set_xlabel("Model")
ax.set_ylabel("Accuracy")
ax.set_title("Model Comparison - Accuracy")
ax.set_xticks(x)
ax.set_xticklabels(comparison_df["Model"])
ax.legend()
ax.set_ylim(0, 1)

# Add value labels on bars
for bar in bars1:
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        bar.get_height() + 0.01,
        f"{bar.get_height():.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )
for bar in bars2:
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        bar.get_height() + 0.01,
        f"{bar.get_height():.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
plt.show()
print("Saved: model_comparison.png")


# ============================================================
# STEP 7: BEST MODEL - CONFUSION MATRIX
# ============================================================
print("\n[STEP 7] Confusion Matrix for Best Model...")

# Select best model
best_model_name = comparison_df.iloc[0]["Model"]
best_model_data = results[best_model_name]
print(f"Best Model: {best_model_name}")

# Get predictions from best model
if best_model_name == "Naive Bayes":
    best_pred = nb_test_pred
elif best_model_name == "Logistic Regression":
    best_pred = lr_test_pred
else:
    best_pred = svm_test_pred

# Confusion Matrix
genres = sorted(y_test.unique())
cm = confusion_matrix(y_test, best_pred, labels=genres)

plt.figure(figsize=(16, 12))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=genres,
    yticklabels=genres,
)
plt.title(f"Confusion Matrix - {best_model_name}", fontsize=16)
plt.xlabel("Predicted Genre", fontsize=12)
plt.ylabel("Actual Genre", fontsize=12)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Saved: confusion_matrix.png")


# ============================================================
# STEP 8: HYPERPARAMETER TUNING (Best Model with GridSearch)
# ============================================================
print("\n[STEP 8] Hyperparameter Tuning...")

# Create a pipeline for the best approach
# We'll tune Logistic Regression as it typically performs best
pipeline = Pipeline(
    [
        (
            "tfidf",
            TfidfVectorizer(
                sublinear_tf=True,
                min_df=2,
                max_df=0.95,
            ),
        ),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]
)

# Parameter grid
param_grid = {
    "tfidf__max_features": [30000, 50000],
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.5, 1.0, 5.0],
}

print("Running GridSearchCV (this may take a few minutes)...")
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1,
)
grid_search.fit(X_tr, y_tr)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best CV Score   : {grid_search.best_score_:.4f}")

# Evaluate tuned model
tuned_val_pred = grid_search.predict(X_val)
tuned_val_acc = accuracy_score(y_val, tuned_val_pred)
print(f"Tuned Validation Accuracy: {tuned_val_acc:.4f}")

tuned_test_pred = grid_search.predict(X_test_text)
tuned_test_acc = accuracy_score(y_test, tuned_test_pred)
print(f"Tuned Test Accuracy      : {tuned_test_acc:.4f}")


# ============================================================
# STEP 9: SAVE THE BEST MODEL
# ============================================================
print("\n[STEP 9] Saving the Best Model...")

# Save the tuned pipeline (includes TF-IDF + Classifier)
joblib.dump(grid_search.best_estimator_, "movie_genre_classifier.pkl")
print("Model saved as: movie_genre_classifier.pkl")

# Also save using the manually built TF-IDF + best model
joblib.dump(tfidf, "tfidf_vectorizer.pkl")
joblib.dump(results[best_model_name]["model"], f"best_model_{best_model_name}.pkl")


# ============================================================
# STEP 10: PREDICTION ON NEW MOVIES
# ============================================================
print("\n[STEP 10] Predicting Genre for New Movies...")
print("=" * 60)

# Load saved model
loaded_model = joblib.load("movie_genre_classifier.pkl")

# Sample new movie descriptions
new_movies = [
    {
        "title": "Space Warriors",
        "description": "A group of astronauts embark on a dangerous mission "
        "to save Earth from an alien invasion. With advanced "
        "weapons and spacecraft, they battle through the galaxy "
        "to protect humanity from extinction.",
    },
    {
        "title": "Love in Paris",
        "description": "Two strangers meet at a cafe in Paris and fall in "
        "love over the course of a summer. But their different "
        "backgrounds and a secret from the past threaten to "
        "tear them apart.",
    },
    {
        "title": "The Dark Alley",
        "description": "A detective investigates a series of mysterious "
        "murders in a small town. As he digs deeper, he "
        "discovers a horrifying secret lurking beneath the "
        "surface that puts his own life in danger.",
    },
    {
        "title": "Laugh Out Loud",
        "description": "A clumsy office worker accidentally becomes the "
        "CEO of a major company. Hilarious situations ensue "
        "as he tries to navigate corporate life while hiding "
        "his incompetence from everyone.",
    },
    {
        "title": "The Last Stand",
        "description": "In a post-apocalyptic world, a lone soldier fights "
        "against hordes of zombies to reach a safe haven. "
        "Along the way, he encounters survivors who join his "
        "quest for survival.",
    },
    {
        "title": "History Untold",
        "description": "A documentary exploring the untold stories of World "
        "War II, featuring interviews with veterans and rare "
        "archival footage that sheds new light on historical "
        "events.",
    },
]

print("\n" + "-" * 60)
print(f"{'Movie Title':<25} | {'Predicted Genre':<20}")
print("-" * 60)

for movie in new_movies:
    # Clean the description
    cleaned = clean_text(movie["description"])
    # Predict
    prediction = loaded_model.predict([cleaned])[0]
    print(f"{movie['title']:<25} | {prediction:<20}")

print("-" * 60)


# ============================================================
# STEP 11: INTERACTIVE PREDICTION
# ============================================================
print("\n[STEP 11] Interactive Genre Predictor")
print("=" * 60)


def predict_genre(description):
    """Predict genre for a given movie description."""
    cleaned = clean_text(description)
    model = joblib.load("movie_genre_classifier.pkl")
    prediction = model.predict([cleaned])[0]
    return prediction


# Interactive loop
print("\nType a movie plot description to predict its genre.")
print("Type 'quit' to exit.\n")

while True:
    user_input = input("Enter movie description: ").strip()
    if user_input.lower() in ["quit", "exit", "q"]:
        print("Goodbye!")
        break
    if len(user_input) < 10:
        print("Please enter a longer description.\n")
        continue

    genre = predict_genre(user_input)
    print(f">>> Predicted Genre: {genre}\n")


# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("   FINAL SUMMARY")
print("=" * 60)
print(f"""
Dataset:
  - Training samples : {train_data.shape[0]}
  - Test samples     : {test_data.shape[0]}
  - Number of Genres : {train_data['Genre'].nunique()}

Model Performance (Test Accuracy):
  - Naive Bayes       : {nb_test_acc:.4f} ({nb_test_acc*100:.2f}%)
  - Logistic Regression: {lr_test_acc:.4f} ({lr_test_acc*100:.2f}%)
  - SVM (LinearSVC)   : {svm_test_acc:.4f} ({svm_test_acc*100:.2f}%)
  - Tuned (GridSearch) : {tuned_test_acc:.4f} ({tuned_test_acc*100:.2f}%)

Best Model: {best_model_name}
Saved Files:
  - movie_genre_classifier.pkl (Tuned Pipeline)
  - tfidf_vectorizer.pkl
  - genre_distribution.png
  - text_length_distribution.png
  - model_comparison.png
  - confusion_matrix.png
""")
print("=" * 60)
print("   TASK 1 COMPLETED SUCCESSFULLY!")
print("=" * 60)