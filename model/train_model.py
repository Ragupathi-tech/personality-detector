import pandas as pd
import numpy as np
import re
import os
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Ensure nltk packages are downloaded (only downloads if not present)
nltk.download('stopwords', quiet=True)

# 1. Text Preprocessing Function
def preprocess_text(text):
    """
    Cleans textual data by removing special characters, converting to lowercase,
    tokenizing, removing stopwords, and applying stemming.
    """
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Convert to lowercase
    text = text.lower()
    
    # Tokenization and removing stopwords
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    words = text.split()
    
    # Stemming and stopword removal
    cleaned_words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(cleaned_words)

def main():
    print("=== Personality Trait Classification - Model Training ===")
    
    # Paths adjustment for running from different directories
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    
    df_path = os.path.join(project_root, 'dataset', 'personality_dataset.csv')
    
    if not os.path.exists(df_path):
        print(f"Error: Dataset not found at {df_path}.")
        print("Please run `python dataset/generate_dataset.py` first to generate the synthetic data.")
        return
        
    print(f"Loading dataset from: {df_path}")
    df = pd.read_csv(df_path)
    
    print("Preprocessing textual data (this may take a moment)...")
    df['cleaned_text'] = df['text'].apply(preprocess_text)
    
    # 2. Train-Test Split
    X = df['cleaned_text']
    y = df['personality_trait']
    print(f"Dataset shape: {df.shape}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. TF-IDF Vectorization
    print("Converting text into numerical form using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # 4. Model Building & Comparison
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Support Vector Machine": SVC(kernel='linear', probability=True, random_state=42)
    }
    
    best_model = None
    best_accuracy = 0
    best_model_name = ""
    
    print("\n--- Model Performance Comparison ---")
    for name, model in models.items():
        # Train model
        model.fit(X_train_tfidf, y_train)
        
        # Predict
        y_pred = model.predict(X_test_tfidf)
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        print(f"\n[{name}]")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-Score : {f1:.4f}")
        
        # Determine best model based on accuracy
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name
            
    print(f"\nBest Model elected: {best_model_name} (Accuracy: {best_accuracy:.4f})")
    
    # Display Confusion Matrix for the best model
    print(f"\n--- Detailed Evaluation for {best_model_name} ---")
    y_pred_best = best_model.predict(X_test_tfidf)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_best))
    
    print("\nClassification Report (Precision, Recall, F1 for each trait):")
    print(classification_report(y_test, y_pred_best))
    
    # 5. Save the vectorizer and best model for Backend
    # Make sure 'saved_models' directory exists in project root
    models_dir = os.path.join(project_root, 'saved_models')
    os.makedirs(models_dir, exist_ok=True)
    
    print("\nSaving the Best Model and Vectorizer...")
    joblib.dump(best_model, os.path.join(models_dir, 'personality_model.joblib'))
    joblib.dump(vectorizer, os.path.join(models_dir, 'tfidf_vectorizer.joblib'))
    
    classes_path = os.path.join(models_dir, 'classes.joblib')
    joblib.dump(best_model.classes_, classes_path)

    print("✅ Files saved successfully in 'saved_models/' folder.")
    print(" - personality_model.joblib")
    print(" - tfidf_vectorizer.joblib")
    print(" - classes.joblib")
    print("\nTraining complete! You can now start the Backend API.")

if __name__ == "__main__":
    main()
