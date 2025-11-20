"""
Hyperparameter Tuning Tools for Random Forest
Tools used by the HP Tuning Agent to optimize Random Forest hyperparameters
"""
import time
import json
import pandas as pd
from typing import Dict, Any
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.datasets import fetch_openml


# Pydantic models for structured inputs
class Hyperparameters(BaseModel):
    """Hyperparameters for Random Forest model"""
    n_estimators: int = Field(description="The number of trees in the forest", ge=10, le=500)
    max_depth: int = Field(description="The maximum depth of the trees", ge=5, le=50)
    min_samples_split: int = Field(description="The minimum number of samples required to split an internal node", ge=2, le=20)
    min_samples_leaf: int = Field(description="The minimum number of samples required to be at a leaf node", ge=1, le=10)


def preprocess_data() -> tuple:
    """
    Load and preprocess the Census Income dataset.
    
    Returns:
        Tuple containing preprocessed features (X) and target (y)
    """
    # Load the Census Income dataset
    census = fetch_openml(name='adult', version=2, as_frame=True)
    X = census.data
    y = (census.target == '>50K').astype(int)
    
    # Preprocess data (convert categorical to numeric)
    X = pd.get_dummies(X)
    return X, y


@tool("train_random_forest", args_schema=Hyperparameters)
def train_random_forest(
    n_estimators: int,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int
) -> str:
    """
    Train a Random Forest model with given hyperparameters and return performance metrics.
    
    This tool trains the model on Census Income dataset and evaluates it using AUC score.
    Use this tool to test different hyperparameter combinations during optimization.
    
    Args:
        n_estimators: Number of trees in the forest (10-500)
        max_depth: Maximum depth of trees (5-50)
        min_samples_split: Minimum samples to split node (2-20)
        min_samples_leaf: Minimum samples at leaf node (1-10)
    
    Returns:
        JSON string with AUC score, accuracy, and training time
    """
    try:
        print(f"\n🔧 TOOL CALLED: train_random_forest")
        print(f"   Hyperparameters: n_estimators={n_estimators}, max_depth={max_depth}")
        print(f"                    min_samples_split={min_samples_split}, min_samples_leaf={min_samples_leaf}")
        
        # Preprocess the data and split into training/test set
        X, y = preprocess_data()
        X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Initialize the Random Forest model with the provided hyperparameters
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )
        
        # Train the model and measure the time taken
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Predict probabilities and calculate metrics
        y_pred_proba = model.predict_proba(X_valid)[:, 1]
        y_pred = model.predict(X_valid)
        
        auc = roc_auc_score(y_valid, y_pred_proba)
        accuracy = accuracy_score(y_valid, y_pred)
        
        result = {
            'auc': round(auc, 4),
            'accuracy': round(accuracy, 4),
            'training_time': round(training_time, 2),
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'min_samples_split': min_samples_split,
            'min_samples_leaf': min_samples_leaf
        }
        
        print(f"   ✅ Training completed: AUC={result['auc']}, Accuracy={result['accuracy']}, Time={result['training_time']}s")
        
        return json.dumps(result)
        
    except Exception as e:
        error_msg = f"Error in train_random_forest: {str(e)}"
        print(f"   ❌ {error_msg}")
        return json.dumps({"error": error_msg})


@tool("save_best_hyperparameters")
def save_best_hyperparameters(
    n_estimators: int,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    auc: float,
    accuracy: float
) -> str:
    """
    Save the best hyperparameters found during optimization to a JSON file.
    
    Use this tool when you've found the optimal hyperparameters to persist them for training.
    
    Args:
        n_estimators: Best number of trees
        max_depth: Best maximum depth
        min_samples_split: Best min samples to split
        min_samples_leaf: Best min samples at leaf
        auc: Best AUC score achieved
        accuracy: Best accuracy achieved
    
    Returns:
        Success or error message
    """
    try:
        print(f"\n💾 TOOL CALLED: save_best_hyperparameters")
        
        best_params = {
            'hyperparameters': {
                'n_estimators': n_estimators,
                'max_depth': max_depth,
                'min_samples_split': min_samples_split,
                'min_samples_leaf': min_samples_leaf
            },
            'performance': {
                'auc': auc,
                'accuracy': accuracy
            },
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Save to logs directory
        import os
        os.makedirs('logs', exist_ok=True)
        filepath = 'logs/best_hyperparameters.json'
        
        with open(filepath, 'w') as f:
            json.dump(best_params, f, indent=4)
        
        print(f"   ✅ Best hyperparameters saved to {filepath}")
        print(f"      AUC: {auc}, Accuracy: {accuracy}")
        
        return f"Successfully saved best hyperparameters to {filepath}. AUC: {auc}, Accuracy: {accuracy}"
        
    except Exception as e:
        error_msg = f"Error saving hyperparameters: {str(e)}"
        print(f"   ❌ {error_msg}")
        return error_msg


@tool("get_hyperparameter_recommendations")
def get_hyperparameter_recommendations(previous_results: str = "") -> str:
    """
    Get recommendations for hyperparameter ranges based on dataset characteristics.
    
    This tool provides guidance on reasonable hyperparameter ranges for the Census Income dataset.
    
    Args:
        previous_results: Optional JSON string of previous experiments to guide recommendations
    
    Returns:
        JSON string with recommended hyperparameter ranges and strategies
    """
    try:
        print(f"\n📊 TOOL CALLED: get_hyperparameter_recommendations")
        
        recommendations = {
            'dataset_info': {
                'name': 'Census Income (Adult)',
                'samples': '~48,000',
                'features': '~100 (after one-hot encoding)',
                'task': 'Binary classification'
            },
            'hyperparameter_ranges': {
                'n_estimators': {
                    'recommended_range': [50, 100, 150, 200, 300],
                    'rationale': 'More trees generally improve performance but increase training time. Start with 100-200.'
                },
                'max_depth': {
                    'recommended_range': [10, 15, 20, 25, 30, None],
                    'rationale': 'Deeper trees can capture complex patterns but may overfit. Start with 15-25.'
                },
                'min_samples_split': {
                    'recommended_range': [2, 5, 10, 20],
                    'rationale': 'Controls overfitting. Lower values allow more splits. Start with 2-5.'
                },
                'min_samples_leaf': {
                    'recommended_range': [1, 2, 4, 8],
                    'rationale': 'Ensures leaf nodes have enough samples. Start with 1-2.'
                }
            },
            'optimization_strategy': {
                'phase_1': 'Broad search: Test wide range of n_estimators and max_depth',
                'phase_2': 'Fine-tune: Adjust min_samples_split and min_samples_leaf',
                'phase_3': 'Refinement: Small adjustments around best configuration',
                'stopping_criteria': 'Stop when AUC improvement < 0.001 for 5 consecutive iterations'
            },
            'baseline_suggestion': {
                'n_estimators': 100,
                'max_depth': 20,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'expected_auc': '~0.88-0.92'
            }
        }
        
        print(f"   ✅ Recommendations generated")
        
        return json.dumps(recommendations, indent=2)
        
    except Exception as e:
        error_msg = f"Error getting recommendations: {str(e)}"
        print(f"   ❌ {error_msg}")
        return json.dumps({"error": error_msg})
