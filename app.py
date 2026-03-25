from flask import Flask, request, jsonify, render_template
import joblib
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)

# Download NLTK data if not present
nltk.download('stopwords', quiet=True)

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

# Get absolute paths to models
project_root = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(project_root, 'saved_models', 'personality_model.joblib')
VECTORIZER_PATH = os.path.join(project_root, 'saved_models', 'tfidf_vectorizer.joblib')

# Attempt to load models globally (so it only happens once on startup)
model = None
vectorizer = None

try:
    print(f"Loading model from: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("✅ Model and Vectorizer loaded successfully.")
except Exception as e:
    print(f"⚠️ Warning: Model could not be loaded. Please ensure you run `python model/train_model.py` first. Error: {e}")

@app.route('/')
def home():
    """Renders the frontend HTML."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint to predict personality trait from text."""
    if model is None or vectorizer is None:
        return jsonify({
            'error': 'ML Model is not trained yet. Please run `python model/train_model.py` first.'
        }), 500
        
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided.'}), 400
        
    user_text = data['text']
    
    # Handle empty text
    if not user_text.strip():
        return jsonify({'error': 'Text cannot be empty.'}), 400
        
    cleaned_text = preprocess_text(user_text)
    
    # If text only contained stop words or special chars
    if not cleaned_text:
        return jsonify({'error': 'Please provide more meaningful text.'}), 400
    
    # Vectorize using TF-IDF
    vectorized_text = vectorizer.transform([cleaned_text])
    
    # Predict dominant trait
    prediction = model.predict(vectorized_text)[0]
    
    # Predict probabilities for all traits
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vectorized_text)[0]
        classes = model.classes_
        
        # Create dictionary of class -> percentage probability
        prob_dict = {str(classes[i]): round(float(prob) * 100, 2) for i, prob in enumerate(probabilities)}
        
        # Sort by highest probability first
        prob_dict = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))
    else:
        prob_dict = {str(prediction): 100.0}
        
    return jsonify({
        'prediction': str(prediction),
        'probabilities': prob_dict
    })

if __name__ == '__main__':
    # Run server on all interfaces, port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
