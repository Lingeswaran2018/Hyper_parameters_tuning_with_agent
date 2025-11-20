# 🤖 Auto HP Multi-Agent System

An autonomous multi-agent system built with **LangChain** and **LangGraph** that optimizes Random Forest hyperparameters, trains models, and makes predictions on the Census Income dataset.

## 🎯 Overview

This project demonstrates a complete **production-ready multi-agent ML pipeline**:

1. **🔧 HP Tuning Agent**: Autonomously finds optimal hyperparameters through iterative experimentation
2. **🎯 Training Agent**: Trains the final production model with best hyperparameters
3. **🔮 Prediction Agent**: Makes income predictions with interactive mode
4. **🎭 Supervisor Agent**: Orchestrates all agents with intelligent routing and execution tracking

### Key Features

✅ **Fully Autonomous HP Optimization** - Agent iteratively improves hyperparameters  
✅ **Transparent Execution** - See every tool call and agent decision in real-time  
✅ **LangSmith Integration** - Full tracing and monitoring of agent behavior  
✅ **Interactive Prediction** - Chat-based interface for making predictions  
✅ **Production Ready** - Clean architecture with proper separation of concerns  
✅ **Execution Tracking** - Prevents redundant agent calls with ✅/⏸️ status indicators

---

## 📁 Project Structure

```
Auto_Hp/
├── main.py                              # Entry point with interactive menu (7 modes)
├── visualize_graphs.py                  # Standalone graph visualization script
├── requirements.txt                     # Python dependencies
├── pyproject.toml                       # Project metadata
├── .env                                 # Configuration (API keys)
├── .gitignore                           # Git ignore patterns
│
├── src/
│   ├── __init__.py                      # Package initialization
│   │
│   ├── core/                            # Base classes & state management
│   │   ├── __init__.py
│   │   ├── base_agent.py                # Abstract BaseAgent class
│   │   └── state.py                     # AgentState TypedDict
│   │
│   ├── agents/                          # Specialized agents
│   │   ├── __init__.py
│   │   ├── Hp_tuning_agent.py           # Hyperparameter optimization agent
│   │   ├── training_agent.py            # Model training agent
│   │   ├── prediction_agent.py          # Income prediction agent
│   │   └── supervisor_agent.py          # Supervisor/orchestration agent
│   │
│   ├── tools/                           # LangChain tools (@tool decorated)
│   │   ├── __init__.py
│   │   ├── Random_forest_Hp_tuning_tool.py   # 3 HP tuning tools
│   │   └── training_tool.py                   # 5 training & prediction tools
│   │
│   ├── utils/                           # Utilities
│   │   ├── __init__.py
│   │   ├── config.py                    # Config & LangSmith setup
│   │   └── logger.py                    # Logging utilities
│   │
│   └── output/                          # Output directory (empty, reserved)
│
├── logs/                                # Generated outputs & artifacts
│   ├── best_hyperparameters.json        # Optimal HP configuration
│   ├── final_model.pkl                  # Trained RandomForest model
│   ├── feature_names.json               # Feature metadata
│   ├── experiment_logs.txt              # Detailed experiment logs
│   └── graphs/                          # Agent workflow diagrams (PNG)
│       ├── hp_tuning_agent.png
│       ├── training_agent.png
│       ├── prediction_agent.png
│       └── supervisor_agent.png
│
├── README.md                                    # Documentation  
│
│
└── Research_papers/                     # Research & reference materials
```

---

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Navigate to project directory
cd Auto_Hp

# Activate virtual environment (if created)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

Create a `.env` file in the project root:

```env
# Required
OPENAI_API_KEY=your_openai_api_key_here

# Optional: LangSmith tracing (highly recommended!)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=Auto-HP-Tuning

# Optional: Model configuration
OPENAI_MODEL=gpt-4o-mini
TEMPERATURE=0.1
```

### 3. Run the System

```bash
python main.py
```

You'll see an interactive menu:

```
🤖 AUTO HP MULTI-AGENT SYSTEM
Choose a mode:
  1. 🔧 HP Tuning Only (Find best hyperparameters)
  2. 🎯 Training Only (Train model with best HP)
  3. 🔮 Interactive Prediction (Predict for individuals)
  4. 🚀 Full Pipeline (HP Tuning → Training → Predictions)
  5. 📊 Custom Request (Talk to supervisor)
  6. 🎨 Visualize Agent Graphs (Save workflow diagrams)
  7. ❌ Exit

Enter choice (1-7):
```

---

## 📖 Usage Modes

### Mode 1: HP Tuning Only (Recommended First Step)

**Purpose**: Find optimal hyperparameters through autonomous experimentation

```
Choose option 1
```

**What happens**:
1. Agent gets hyperparameter recommendations for the dataset
2. Tests baseline configuration
3. Iteratively proposes and tests new configurations
4. Tracks best AUC score
5. Stops after 5 iterations without improvement (or 15 total)
6. Saves best configuration to `logs/best_hyperparameters.json`

**Example output**:
```
🔧 TOOL CALLED: train_random_forest
   Hyperparameters: n_estimators=100, max_depth=20
                    min_samples_split=2, min_samples_leaf=1
   ✅ Training completed: AUC=0.9012, Accuracy=0.8456, Time=12.3s

💭 Agent Reasoning:
The baseline configuration achieved AUC of 0.9012. This is a good start.
I'll next try increasing n_estimators to 200 to see if more trees improve performance...
```

**Duration**: 5-15 minutes (depends on iterations)

---

### Mode 2: Training Only

**Purpose**: Train production model with optimized hyperparameters

**Prerequisites**: Must run Mode 1 first (or have `logs/best_hyperparameters.json`)

```
Choose option 2
```

**What happens**:
1. Loads best hyperparameters from HP tuning
2. Trains final RandomForestClassifier
3. Evaluates on test set
4. Saves model to `logs/final_model.pkl`
5. Reports detailed performance metrics

**Example output**:
```
🎯 TOOL CALLED: train_final_model
   Training with: n_estimators=200, max_depth=25
   ✅ Model trained successfully!
      AUC: 0.9234, Accuracy: 0.8567
      Model saved to: logs/final_model.pkl

📈 TOOL CALLED: get_model_performance
   Overall Metrics: AUC=0.9234, Accuracy=0.8567
   <=50K: Precision=0.89, Recall=0.92, F1=0.90
   >50K:  Precision=0.78, Recall=0.71, F1=0.74
```

**Duration**: ~30-60 seconds

---

### Mode 3: Interactive Prediction

**Purpose**: Predict income for individuals with chat-based interface

**Prerequisites**: Must run Mode 2 first (requires trained model)

```
Choose option 3
```

**Usage**:
- **Quick mode**: Use pre-filled sample individual
- **Custom mode**: Enter your own attributes
- **Type 'quit'** to exit

**Example interaction**:
```
🔮 INTERACTIVE PREDICTION MODE

Choice (quick/custom/quit): custom

Age: 35
Workclass: Private
Education: Bachelors
Education-num: 13
Marital status: Married-civ-spouse
Occupation: Tech-support
...

🔮 TOOL CALLED: predict_income
   Input: age=35, education=Bachelors, occupation=Tech-support
   ✅ Prediction: >50K (probability: 0.6234)

💭 Agent Response:
Based on the model's analysis, this individual is predicted to earn MORE than $50K per year
with a probability of 62.34% (Medium confidence).

Key factors contributing to this prediction:
- Bachelors degree education level
- Married status (typically correlates with higher income)
- Tech-support occupation
- Full-time hours (40 per week)
```

---

### Mode 4: Full Pipeline (Recommended for First Run)

**Purpose**: Complete end-to-end workflow from optimization to predictions

```
Choose option 4
```

**What happens**:
1. **Step 1/3**: HP Tuning Agent optimizes hyperparameters (5-15 min)
   - Finds best configuration and saves to `logs/best_hyperparameters.json`
2. **Step 2/3**: Training Agent trains final model (30-60 sec)
   - Trains with optimal HP and saves to `logs/final_model.pkl`
3. **Step 3/3**: Interactive Prediction mode launches automatically
   - Make predictions with the freshly trained model

**Example execution**:
```
🚀 COMPLETE PIPELINE MODE
Running: HP Tuning → Training → Model Ready → Predictions

────────────────────────────────────────────────────────────────────────────────
  Step 1/3: Hyperparameter Optimization
────────────────────────────────────────────────────────────────────────────────

🔧 TOOL CALLED: train_random_forest
   ✅ AUC=0.9012, Accuracy=0.8456
...
✅ Best hyperparameters found and saved to logs/best_hyperparameters.json

────────────────────────────────────────────────────────────────────────────────
  Step 2/3: Model Training
────────────────────────────────────────────────────────────────────────────────

🎯 TOOL CALLED: train_final_model
   ✅ Model trained and saved to logs/final_model.pkl

────────────────────────────────────────────────────────────────────────────────
  Step 3/3: Interactive Predictions
────────────────────────────────────────────────────────────────────────────────

Model is ready! Now you can make predictions.

🔮 INTERACTIVE PREDICTION MODE
Choice (quick/custom/quit): _

────────────────────────────────────────────────────────────────────────────────
  ✅ Full Pipeline Completed
────────────────────────────────────────────────────────────────────────────────

Summary:
  ✅ Best hyperparameters: logs/best_hyperparameters.json
  ✅ Trained model: logs/final_model.pkl
  ✅ Predictions: Completed interactively
```

**Duration**: 5-20 minutes total (depending on HP tuning iterations)

---

### Mode 5: Custom Request

**Purpose**: Free-form conversation with supervisor

```
Choose option 5
Enter your request: Compare the performance of n_estimators=100 vs 200
```

The supervisor will route to the appropriate agent based on your request.

---

### Mode 6: Visualize Agent Graphs

**Purpose**: Generate and save agent workflow diagrams as PNG images

```
Choose option 6
```

**What happens**:
1. Creates `logs/graphs/` directory
2. Generates workflow diagram for each agent:
   - `hp_tuning_agent.png` - HP optimization workflow
   - `training_agent.png` - Model training workflow
   - `prediction_agent.png` - Prediction workflow
   - `supervisor_agent.png` - Supervisor routing logic

**Example output**:
```
📊 VISUALIZING AGENT GRAPHS

Generating HP Tuning Agent graph...
  ✅ Saved to logs/graphs/hp_tuning_agent.png
Generating Training Agent graph...
  ✅ Saved to logs/graphs/training_agent.png
Generating Prediction Agent graph...
  ✅ Saved to logs/graphs/prediction_agent.png
Generating Supervisor Agent graph...
  ✅ Saved to logs/graphs/supervisor_agent.png

────────────────────────────────────────────────────────────────────────────────
  ✅ All Graphs Generated
────────────────────────────────────────────────────────────────────────────────

Graphs saved to logs/graphs/ directory:
  - hp_tuning_agent.png
  - training_agent.png
  - prediction_agent.png
  - supervisor_agent.png
```

**Requirements**: Install `grandalf` for graph rendering:
```bash
pip install grandalf
```

**Use cases**:
- Understanding agent workflow structure
- Documentation and presentations
- Debugging agent behavior
- Visualizing ReAct pattern (Reasoning → Acting → Observing)

**Jupyter Support**: Use `visualize_graphs.py` for inline display in notebooks

---

## 🏗️ Architecture

### Agent Hierarchy

```
SupervisorAgent
├── HpTuningAgent
│   ├── train_random_forest
│   ├── save_best_hyperparameters
│   └── get_hyperparameter_recommendations
│
├── TrainingAgent
│   ├── load_best_hyperparameters
│   ├── train_final_model
│   └── get_model_performance
│
└── PredictionAgent
    ├── predict_income
    └── get_model_performance
```

**Visualize Workflows**: Run `python main.py` → Option 6 to generate PNG diagrams

### Data Flow

```
User Request
    ↓
SupervisorAgent (analyzes & routes)
    ↓
Specialized Agent (HP/Training/Prediction)
    ↓
Tools (execute ML operations)
    ↓
Results (logged & returned)
    ↓
Supervisor (decides next step or finish)
```

### BaseAgent Pattern

All agents inherit from `BaseAgent`:

```python
class BaseAgent(ABC):
    def __init__(self, model, checkpointer, verbose=True)
    
    @abstractmethod
    def _get_tools(self) -> List[BaseTool]
    
    @abstractmethod
    def _make_graph(self) -> StateGraph
    
    def invoke(self, state, config) -> dict
    def stream(self, state, config)
    def visualize_graph(self, output_path) -> bytes
    def display_graph(self)  # For Jupyter notebooks
```

**Benefits**:
- Consistent interface across all agents
- Built-in logging and error handling
- Memory management via checkpointer
- ReAct pattern workflow (Reasoning → Acting)
- Graph visualization for workflow understanding

---

## 🛠️ Tools Reference

### HP Tuning Tools

#### `train_random_forest`
Trains Random Forest with given hyperparameters and returns AUC/accuracy.

**Parameters**:
- `n_estimators` (10-500): Number of trees
- `max_depth` (5-50): Maximum tree depth
- `min_samples_split` (2-20): Min samples to split node
- `min_samples_leaf` (1-10): Min samples at leaf

**Returns**: `{"auc": 0.92, "accuracy": 0.85, "training_time": 12.3}`

---

#### `save_best_hyperparameters`
Saves optimal configuration to `logs/best_hyperparameters.json`.

---

#### `get_hyperparameter_recommendations`
Provides dataset-specific HP ranges and optimization strategies.

---

### Training & Prediction Tools

#### `load_best_hyperparameters`
Loads saved optimal configuration from HP tuning phase.

---

#### `train_final_model`
Trains production model and saves to `logs/final_model.pkl`.

---

#### `predict_income`
Predicts if individual earns >$50K based on 13 attributes.

**Required attributes**:
- age, workclass, education, education_num
- marital_status, occupation, relationship
- race, sex, capital_gain, capital_loss
- hours_per_week, native_country

**Returns**: `{"prediction": ">50K", "probability": 0.78, "confidence": "High"}`

---

#### `get_model_performance`
Returns comprehensive metrics: AUC, accuracy, precision, recall, F1 for both classes.

---

## 📊 Dataset Information

**Census Income (Adult) Dataset**

- **Source**: OpenML (`fetch_openml(name='adult', version=2)`)
- **Dataset Name**: `adult`
- **Version**: 2
- **Task**: Binary classification - Predict whether a person earns more than $50K/year
- **Target Variable**: `class` (income level)
  - **Class 0**: `<=50K` (Income less than or equal to $50,000)
  - **Class 1**: `>50K` (Income greater than $50,000)
- **Samples**: ~48,842 instances
- **Features**: 14 attributes (13 features + 1 target)
  - **Categorical**: 8 features (workclass, education, marital-status, occupation, relationship, race, sex, native-country)
  - **Numeric**: 6 features (age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week)
  - **After encoding**: ~100+ features (after one-hot encoding categorical variables)
- **Evaluation Metric**: AUC (Area Under ROC Curve) - Primary metric for model optimization
- **Secondary Metrics**: Accuracy, Precision, Recall, F1-Score

**Feature Descriptions**:
- **Demographic**: 
  - `age`: Age in years (continuous)
  - `race`: Race category (White, Black, Asian-Pac-Islander, Amer-Indian-Eskimo, Other)
  - `sex`: Gender (Male, Female)
  - `native-country`: Country of origin
- **Education**: 
  - `education`: Highest education level (Bachelors, HS-grad, Masters, Doctorate, etc.)
  - `education-num`: Numerical encoding of education level (1-16)
- **Work**: 
  - `workclass`: Employment type (Private, Self-emp-not-inc, Federal-gov, State-gov, etc.)
  - `occupation`: Job category (Tech-support, Craft-repair, Sales, Exec-managerial, etc.)
  - `hours-per-week`: Hours worked per week (continuous)
- **Family**: 
  - `marital-status`: Marital status (Married-civ-spouse, Never-married, Divorced, etc.)
  - `relationship`: Relationship in household (Husband, Wife, Not-in-family, Own-child, etc.)
- **Financial**: 
  - `capital-gain`: Capital gains (continuous, often 0)
  - `capital-loss`: Capital losses (continuous, often 0)
  - `fnlwgt`: Final weight (census sampling weight)

**Target Distribution**:
- **<=50K**: ~75% of samples (majority class)
- **>50K**: ~25% of samples (minority class)

**Dataset Characteristics**:
- Real-world data from 1994 US Census
- Imbalanced classes (3:1 ratio)
- Mix of categorical and numerical features
- Some missing values (handled during preprocessing)

---

## 🔍 Monitoring with LangSmith

**Enable tracing** to see full agent execution flow:

1. Sign up at https://smith.langchain.com
2. Get your API key
3. Add to `.env`:
   ```env
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_API_KEY=your_key_here
   LANGCHAIN_PROJECT=Auto-HP-Tuning
   ```

**What you can see**:
- Complete agent reasoning chains
- Tool calls with inputs/outputs
- LLM token usage and latency
- Execution flow visualization
- Error debugging

---

## 🎓 Key Concepts

### ReAct Pattern (Reasoning + Acting)

Agents follow this loop:
1. **Thought**: "I need to test max_depth=25 next"
2. **Action**: Call `train_random_forest(max_depth=25, ...)`
3. **Observation**: Get result `{"auc": 0.93}`
4. **Repeat** until task complete

### Execution Tracking

Supervisor prevents redundant calls:
```python
agent_executions = {
    "hp_tuning": 0,   # Counts "HP_TUNING COMPLETED" messages
    "training": 0,
    "prediction": 0
}

# Shows: HP Tuning: ✅ COMPLETED or ⏸️ NOT RUN YET
```

### Supervisor Routing Logic

```python
if "optimize" or "tune" in request → hp_tuning
if "train" in request → training
if "predict" in request → prediction
if hp_tuning completed → training (pipeline flow)
if agent already ran → skip to next or FINISH
```

---

## 📝 Example Outputs

### Best Hyperparameters (`logs/best_hyperparameters.json`)

```json
{
    "hyperparameters": {
        "n_estimators": 200,
        "max_depth": 25,
        "min_samples_split": 2,
        "min_samples_leaf": 1
    },
    "performance": {
        "auc": 0.9234,
        "accuracy": 0.8567
    },
    "timestamp": "2024-11-15 10:30:45"
}
```

### Terminal Output Example

```
🤖 AUTO HP MULTI-AGENT SYSTEM

🎯 SUPERVISOR: Analyzing request...
📊 EXECUTION STATUS:
   HP Tuning: ⏸️ NOT RUN YET
   Training:  ⏸️ NOT RUN YET

🔧 TOOL CALLED: get_hyperparameter_recommendations
   ✅ Recommendations generated

💭 Agent Reasoning:
I'll start with the baseline configuration: n_estimators=100, max_depth=20,
min_samples_split=2, min_samples_leaf=1. This provides a good starting point.

🔧 TOOL CALLED: train_random_forest
   Hyperparameters: n_estimators=100, max_depth=20
   ✅ Training completed: AUC=0.9012, Accuracy=0.8456, Time=11.2s

💭 Agent Reasoning:
Baseline AUC is 0.9012. I'll try increasing to 200 trees to see if that improves
performance, while keeping other parameters constant for comparison...
```

---

## 🐛 Troubleshooting

### "No saved hyperparameters found"
**Solution**: Run Mode 1 (HP Tuning) first before Mode 2 (Training)

### "No trained model found"
**Solution**: Run Mode 2 (Training) before Mode 3 (Prediction)

### Agent repeats same action
**Solution**: Check supervisor execution tracking is working (should see ✅/⏸️ status)

### Long execution times
**Normal**: HP tuning takes 5-15 minutes (many training iterations)
**Optimization**: Reduce max iterations in `Hp_tuning_agent.py` system message

### LangSmith not working
**Check**: Valid API key in `.env`, `LANGCHAIN_TRACING_V2=true` set correctly

---

## 🔧 Customization

### Change Model
Edit `.env`:
```env
OPENAI_MODEL=gpt-4o  # More powerful, slower
TEMPERATURE=0.0      # More deterministic
```

### Adjust HP Search Space
Edit `src/tools/Random_forest_Hp_tuning_tool.py`:
```python
class Hyperparameters(BaseModel):
    n_estimators: int = Field(..., ge=50, le=300)  # Change ranges
```

### Modify Stopping Criteria
Edit `src/agents/Hp_tuning_agent.py` system message:
```python
"Stop when AUC hasn't improved for 3 consecutive iterations"  # Was 5
"Or after 10 total iterations (to save time)"  # Was 15
```

### Add New Tools
1. Create tool in `src/tools/`
2. Add to agent's `_get_tools()` method
3. Update agent system message with tool description

---

## 📚 Dependencies

**Core**:
- `langchain-core` - LangChain framework
- `langchain-openai` - OpenAI integration
- `langgraph` - Agent workflow graphs

**ML**:
- `scikit-learn` - Random Forest, metrics
- `pandas` - Data manipulation

**Visualization**:
- `grandalf` - Graph layout engine for workflow diagrams
- `IPython` (optional) - Jupyter notebook support

**Utilities**:
- `python-dotenv` - Environment variables
- `pydantic` - Data validation

---

## 🎯 Best Practices

1. **Always run full pipeline first time**: Mode 4 ensures proper setup
2. **Enable LangSmith**: Essential for debugging agent behavior
3. **Check logs directory**: Contains all artifacts (HP, model, features)
4. **Use quick mode for testing**: Fast predictions without manual input
5. **Monitor tool calls**: Verify agents are calling correct tools
6. **Review agent reasoning**: Understand optimization strategy

---

## 🚀 Next Steps

After running the system successfully:

1. **Visualize workflows**: Use Mode 6 to understand agent structure
2. **Experiment with prompts**: Try custom requests in Mode 5
3. **Analyze HP journey**: Review how agent improved configurations
4. **Test edge cases**: Predict for diverse individuals
5. **Extend to other datasets**: Adapt tools for different ML tasks
6. **Add more agents**: Create EvaluationAgent, ExplanationAgent, etc.

---


