"""
Configuration management
"""
import os
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv


def load_config() -> Dict[str, Any]:
    """
    Load configuration from environment variables.
    
    Returns:
        Dictionary with configuration values
    """
    # Load .env file if it exists
    env_path = Path(__file__).parent.parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    
    config = {
        # OpenAI Configuration
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
        "openai_model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        
        # LangSmith Configuration (for tracing)
        "langchain_tracing_v2": os.getenv("LANGCHAIN_TRACING_V2", "true"),
        "langchain_api_key": os.getenv("LANGCHAIN_API_KEY"),
        "langchain_project": os.getenv("LANGCHAIN_PROJECT", "Auto-HP-Tuning"),
        
        # Model Configuration
        "temperature": float(os.getenv("TEMPERATURE", "0.1")),
        "max_tokens": int(os.getenv("MAX_TOKENS", "4000")),
        
        # Paths
        "log_dir": os.getenv("LOG_DIR", "logs"),
        "model_dir": os.getenv("MODEL_DIR", "logs"),
    }
    
    return config


def setup_langsmith():
    """
    Setup LangSmith tracing for monitoring agent execution.
    """
    config = load_config()
    
    if config["langchain_tracing_v2"] == "true" and config["langchain_api_key"]:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = config["langchain_api_key"]
        os.environ["LANGCHAIN_PROJECT"] = config["langchain_project"]
        print(f"✅ LangSmith tracing enabled for project: {config['langchain_project']}")
    else:
        print("ℹ️  LangSmith tracing disabled (set LANGCHAIN_TRACING_V2=true and LANGCHAIN_API_KEY to enable)")


# Dataset attribute options for validation
WORKCLASS_OPTIONS = [
    'Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov',
    'Local-gov', 'State-gov', 'Without-pay', 'Never-worked'
]

EDUCATION_OPTIONS = [
    'Bachelors', 'Some-college', '11th', 'HS-grad', 'Prof-school',
    'Assoc-acdm', 'Assoc-voc', '9th', '7th-8th', '12th', 'Masters',
    '1st-4th', '10th', 'Doctorate', '5th-6th', 'Preschool'
]

MARITAL_STATUS_OPTIONS = [
    'Married-civ-spouse', 'Divorced', 'Never-married', 'Separated',
    'Widowed', 'Married-spouse-absent', 'Married-AF-spouse'
]

OCCUPATION_OPTIONS = [
    'Tech-support', 'Craft-repair', 'Other-service', 'Sales',
    'Exec-managerial', 'Prof-specialty', 'Handlers-cleaners',
    'Machine-op-inspct', 'Adm-clerical', 'Farming-fishing',
    'Transport-moving', 'Priv-house-serv', 'Protective-serv',
    'Armed-Forces'
]

RELATIONSHIP_OPTIONS = [
    'Wife', 'Own-child', 'Husband', 'Not-in-family',
    'Other-relative', 'Unmarried'
]

RACE_OPTIONS = [
    'White', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo',
    'Other', 'Black'
]

SEX_OPTIONS = ['Male', 'Female']

COUNTRY_OPTIONS = [
    'United-States', 'Cambodia', 'England', 'Puerto-Rico', 'Canada',
    'Germany', 'Outlying-US(Guam-USVI-etc)', 'India', 'Japan',
    'Greece', 'South', 'China', 'Cuba', 'Iran', 'Honduras',
    'Philippines', 'Italy', 'Poland', 'Jamaica', 'Vietnam',
    'Mexico', 'Portugal', 'Ireland', 'France', 'Dominican-Republic',
    'Laos', 'Ecuador', 'Taiwan', 'Haiti', 'Columbia', 'Hungary',
    'Guatemala', 'Nicaragua', 'Scotland', 'Thailand', 'Yugoslavia',
    'El-Salvador', 'Trinadad&Tobago', 'Peru', 'Hong', 'Holand-Netherlands'
]
