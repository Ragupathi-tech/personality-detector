# ML-Based Personality Trait Classification from Textual Data

## Overview
This is a complete end-to-end Machine Learning project that predicts Big Five personality traits (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) from text input provided by users.

The project features a full ML pipeline (data generation, text preprocessing, multi-model evaluation), a Python Flask backend API, and a beautiful, modern, responsive frontend user interface styled with glassmorphism.

## Project Structure
- `dataset/generate_dataset.py`: Generates a synthetic dataset for quick-starting the project.
- `model/train_model.py`: Reads the dataset, preprocesses the text, trains 4 distinct ML models, evaluates them, and saves the best model.
- `app.py`: Flask backend web server that loads the serialized ML model and serves the UI predictions.
- `templates/` & `static/`: Frontend interface using HTML, Vanilla Javascript, and premium Vanilla CSS styling.

## Prerequisites
- Python 3.9+ installed on your system.
- Git (optional).

## Step-by-Step Instructions to Run

### 1. Install Dependencies
Open your terminal inside the `personality detector` folder and install the required modules:
```bash
pip install -r requirements.txt
```

### 2. Generate the Dataset
We included a script that automatically generates a dummy dataset mapping paragraphs of text to personality traits. This allows you to run the project instantly without downloading external CSVs or needing Kaggle API keys.
```bash
python dataset/generate_dataset.py
```
*(This creates `personality_dataset.csv` inside the `dataset` folder).*

### 3. Train the Model
Run the model training script. This script will tokenize and clean the text, extract features using TF-IDF, train 4 different algorithms (Logistic Regression, Naive Bayes, Random Forest, SVM), and identify the most accurate one.
```bash
python model/train_model.py
```
*(This produces a detailed evaluation and saves `personality_model.joblib` and `tfidf_vectorizer.joblib` inside a new `saved_models` folder).*

### 4. Run the Application
Start the Flask web server:
```bash
python app.py
```
Wait for the terminal to display `Running on http://127.0.0.1:5000`. Navigate your web browser to `http://localhost:5000` to interact with your Personality Predictor UI!

## Deployment Options
To deploy to platforms like Heroku, Render, or Railway:
1. Create a free account on the service (e.g., Render.com).
2. Connect your GitHub repository containing this project folder.
3. Set the **Build Command** to: `pip install -r requirements.txt`
4. Set the **Start Command** to: `gunicorn app:app`
5. *Note: For free tiers, model loading into memory might be slightly slow initially on cold starts.*
