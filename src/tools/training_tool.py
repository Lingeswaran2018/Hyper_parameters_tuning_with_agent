"""
Training and Prediction Tools for Random Forest
Tools used by Training and Prediction Agents
"""
import json
import time
import pickle
import os
import pandas as pd
from typing import Dict
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from sklearn.datasets import fetch_openml


def preprocess_data() -> tuple:
    """Load and preprocess the Census Income dataset"""
    census = fetch_openml(name='adult', version=2, as_frame=True)
    X = census.data
    y = (census.target == '>50K').astype(int)
    X = pd.get_dummies(X)
    return X, y


@tool("load_best_hyperparameters")
def load_best_hyperparameters() -> str:
    """
    Load the best hyperparameters found during HP optimization.
    
    This tool reads the saved hyperparameters from the HP tuning phase.
    Use this before training the final model.
    
    Returns:
        JSON string with best hyperparameters and performance metrics
    """
    try:
        print(f"\n📂 TOOL CALLED: load_best_hyperparameters")
        
        filepath = 'logs/best_hyperparameters.json'
        
        if not os.path.exists(filepath):
            return json.dumps({
                "error": "No saved hyperparameters found. Please run HP tuning first.",
                "default_params": {
                    "n_estimators": 100,
                    "max_depth": 20,
                    "min_samples_split": 2,
                    "min_samples_leaf": 1
                }
            })
        
        with open(filepath, 'r') as f:
            best_params = json.load(f)
        
        print(f"   ✅ Loaded hyperparameters: {best_params['hyperparameters']}")
        print(f"      Performance: AUC={best_params['performance']['auc']}, Accuracy={best_params['performance']['accuracy']}")
        
        return json.dumps(best_params)
        
    except Exception as e:
        error_msg = f"Error loading hyperparameters: {str(e)}"
        print(f"   ❌ {error_msg}")
        return json.dumps({"error": error_msg})


@tool("train_final_model")
def train_final_model(
    n_estimators: int,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int
) -> str:
    """
    Train the final Random Forest model with the best hyperparameters on full training data.
    
    This tool trains the production model and saves it for later use.
    
    Args:
        n_estimators: Number of trees
        max_depth: Maximum depth of trees
        min_samples_split: Minimum samples to split
        min_samples_leaf: Minimum samples at leaf
    
    Returns:
        JSON string with final model performance metrics
    """
    try:
        print(f"\n🎯 TOOL CALLED: train_final_model")
        print(f"   Training with: n_estimators={n_estimators}, max_depth={max_depth}")
        print(f"                  min_samples_split={min_samples_split}, min_samples_leaf={min_samples_leaf}")
        
        # Load and preprocess data
        X, y = preprocess_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train final model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1
        )
        
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        
        auc = roc_auc_score(y_test, y_pred_proba)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Save model and feature names
        os.makedirs('logs', exist_ok=True)
        model_path = 'logs/final_model.pkl'
        features_path = 'logs/feature_names.json'
        
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        with open(features_path, 'w') as f:
            json.dump({'features': X_train.columns.tolist()}, f)
        
        result = {
            'status': 'success',
            'auc': round(auc, 4),
            'accuracy': round(accuracy, 4),
            'training_time': round(training_time, 2),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'model_saved': model_path,
            'features_saved': features_path
        }
        
        print(f"   ✅ Model trained successfully!")
        print(f"      AUC: {result['auc']}, Accuracy: {result['accuracy']}")
        print(f"      Model saved to: {model_path}")
        
        return json.dumps(result)
        
    except Exception as e:
        error_msg = f"Error training final model: {str(e)}"
        print(f"   ❌ {error_msg}")
        return json.dumps({"error": error_msg})


@tool("predict_income")
def predict_income(
    age: int,
    workclass: str,
    education: str,
    education_num: int,
    marital_status: str,
    occupation: str,
    relationship: str,
    race: str,
    sex: str,
    capital_gain: int,
    capital_loss: int,
    hours_per_week: int,
    native_country: str
) -> str:
    """
    Predict if an individual earns more than $50K based on their attributes.
    
    This tool loads the trained model and makes predictions on new data.
    
    Args:
        age: Age in years
        workclass: Type of employment (e.g., 'Private', 'Self-emp-not-inc', 'Federal-gov')
        education: Education level (e.g., 'Bachelors', 'HS-grad', 'Masters')
        education_num: Years of education (9-16)
        marital_status: Marital status (e.g., 'Married-civ-spouse', 'Never-married')
        occupation: Job type (e.g., 'Tech-support', 'Exec-managerial', 'Sales')
        relationship: Relationship status (e.g., 'Husband', 'Not-in-family')
        race: Race (e.g., 'White', 'Black', 'Asian-Pac-Islander')
        sex: Gender ('Male' or 'Female')
        capital_gain: Capital gains
        capital_loss: Capital losses
        hours_per_week: Hours worked per week
        native_country: Country of origin (e.g., 'United-States', 'India')
    
    Returns:
        JSON string with prediction and probability
    """
    try:
        print(f"\n🔮 TOOL CALLED: predict_income")
        print(f"   Input: age={age}, education={education}, occupation={occupation}")
        
        # Load model
        model_path = 'logs/final_model.pkl'
        features_path = 'logs/feature_names.json'
        
        if not os.path.exists(model_path):
            return json.dumps({
                "error": "No trained model found. Please train the model first."
            })
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        with open(features_path, 'r') as f:
            feature_names = json.load(f)['features']
        
        # Create input dataframe
        input_data = pd.DataFrame([{
            'age': age,
            'workclass': workclass,
            'education': education,
            'education-num': education_num,
            'marital-status': marital_status,
            'occupation': occupation,
            'relationship': relationship,
            'race': race,
            'sex': sex,
            'capital-gain': capital_gain,
            'capital-loss': capital_loss,
            'hours-per-week': hours_per_week,
            'native-country': native_country
        }])
        
        # One-hot encode
        input_encoded = pd.get_dummies(input_data)
        
        # Align with training features
        for col in feature_names:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        input_encoded = input_encoded[feature_names]
        
        # Predict
        prediction = model.predict(input_encoded)[0]
        probability = model.predict_proba(input_encoded)[0, 1]
        
        result = {
            'prediction': '>50K' if prediction == 1 else '<=50K',
            'probability_high_income': round(probability, 4),
            'confidence': 'High' if probability > 0.7 or probability < 0.3 else 'Medium',
            'input_summary': {
                'age': age,
                'education': education,
                'occupation': occupation,
                'hours_per_week': hours_per_week
            }
        }
        
        print(f"   ✅ Prediction: {result['prediction']} (probability: {result['probability_high_income']})")
        
        return json.dumps(result)
        
    except Exception as e:
        error_msg = f"Error making prediction: {str(e)}"
        print(f"   ❌ {error_msg}")
        return json.dumps({"error": error_msg})


@tool("get_model_performance")
def get_model_performance() -> str:
    """
    Get detailed performance metrics of the trained model.
    
    Returns:
        JSON string with comprehensive model performance statistics
    """
    try:
        print(f"\n📈 TOOL CALLED: get_model_performance")
        
        model_path = 'logs/final_model.pkl'
        
        if not os.path.exists(model_path):
            return json.dumps({
                "error": "No trained model found. Please train the model first."
            })
        
        # Load model
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        # Load data for evaluation
        X, y = preprocess_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        result = {
            'overall_metrics': {
                'auc': round(auc, 4),
                'accuracy': round(accuracy, 4)
            },
            'class_metrics': {
                '<=50K': {
                    'precision': round(report['0']['precision'], 4),
                    'recall': round(report['0']['recall'], 4),
                    'f1-score': round(report['0']['f1-score'], 4)
                },
                '>50K': {
                    'precision': round(report['1']['precision'], 4),
                    'recall': round(report['1']['recall'], 4),
                    'f1-score': round(report['1']['f1-score'], 4)
                }
            },
            'test_set_size': len(X_test)
        }
        
        print(f"   ✅ Performance metrics calculated")
        print(f"      AUC: {result['overall_metrics']['auc']}, Accuracy: {result['overall_metrics']['accuracy']}")
        
        return json.dumps(result, indent=2)
        
    except Exception as e:
        error_msg = f"Error getting performance: {str(e)}"
        print(f"   ❌ {error_msg}")
        return json.dumps({"error": error_msg})
