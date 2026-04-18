import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import os
import joblib

def main():
    # Load the dataset
    # Look for the dataset in the current directory or the extracted folder
    data_path = "combined_data.csv/combined_data.csv"
    
    if not os.path.exists(data_path):
        data_path = "combined_data.csv" # Fallback if it's in the same directory directly
        
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please check the path.")
        return

    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Optional: Basic inspection and handling missing values
    print("Data basic info:")
    print(df.info())
    df = df.dropna(subset=['text', 'label'])
    
    # Split features and target
    X = df['text']
    y = df['label']
    
    # Split the dataset into training and testing sets (80% train, 20% test)
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Build a machine learning pipeline
    # Requirement: TF-IDF vectorization with lowercase and English stop words
    # Requirement: Support Vector Machine (SVM) using LinearSVC
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english')),
        ('classifier', LinearSVC(random_state=42))
    ])
    
    # Train the pipeline
    print("Training the LinearSVC model using TF-IDF features...")
    pipeline.fit(X_train, y_train)
    
    # Make predictions on the testing set
    print("Making predictions on the test set...")
    y_pred = pipeline.predict(X_test)
    
    # Evaluate the performance
    print("\n" + "="*30)
    print("Model Evaluation Metrics")
    print("="*30)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=1)
    recall = recall_score(y_test, y_pred, pos_label=1)
    f1 = f1_score(y_test, y_pred, pos_label=1)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    print("\nConfusion Matrix:")
    print("-------------")
    print(pd.DataFrame(
        conf_matrix, 
        columns=['Predicted Ham', 'Predicted Spam'], 
        index=['Actual Ham', 'Actual Spam']
    ))
    print("=============\n")

    # Save the trained pipeline using joblib
    model_filename = 'spam_classifier_model.pkl'
    print(f"Saving the trained model to {model_filename}...")
    joblib.dump(pipeline, model_filename)
    print("Model saved successfully!")

if __name__ == "__main__":
    main()
