# ⚡ Quick Start Guide

Get up and running with the Auto HP Multi-Agent System in 5 minutes!

## 🎯 Prerequisites

- Python 3.10+
- OpenAI API key
- (Optional) LangSmith API key for tracing

## 📦 Installation

```bash
# 1. Navigate to project
cd Auto_Hp

# 2. Activate virtual environment (if exists)
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 🔑 Configuration

Create `.env` file in project root:

```env
# Required
OPENAI_API_KEY=sk-your-key-here

# Optional but recommended
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your-langsmith-key
LANGCHAIN_PROJECT=Auto-HP-Tuning
```

## 🚀 First Run

```bash
python main.py
```

Select **Option 4: Full Pipeline**

This will:
1. ✅ Optimize hyperparameters 
2. ✅ Train production model 
3. ✅ Save everything to `logs/`

## 📊 What You'll See

```
🎯 SUPERVISOR: Analyzing request...

🔧 TOOL CALLED: get_hyperparameter_recommendations
   ✅ Recommendations generated

🔧 TOOL CALLED: train_random_forest
   Hyperparameters: n_estimators=100, max_depth=20
   ✅ Training completed: AUC=0.9012, Accuracy=0.8456

💭 Agent Reasoning:
Baseline AUC is 0.9012. I'll try increasing n_estimators to 200...
```

## 🎮 Next Steps

After first run completes:

### Make Predictions
```bash
python main.py

```

### Check Results
```
logs/
├── best_hyperparameters.json  # Optimal config
├── final_model.pkl            # Trained model
└── feature_names.json         # Feature metadata
```

## 🔍 Monitoring (Optional)

Visit [LangSmith](https://smith.langchain.com) to see:
- Complete agent reasoning chains
- Tool calls with inputs/outputs  
- Execution flow visualization

## 🐛 Troubleshooting

### "No module named 'src'"
```bash
# Make sure you're in Auto_Hp directory
cd Auto_Hp
python main.py
```

### "OpenAI API key not found"
- Check `.env` file exists
- Verify `OPENAI_API_KEY=sk-...` is correct

## 📚 Learn More

- **Full Documentation**: See [README.md](README.md)
- **Architecture**: Check `src/` folder structure
- **Customize**: Edit agent prompts in `src/agents/`

---

**Ready to go!** Run `python main.py` and select option 4.
