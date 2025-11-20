"""
Main entry point for the Auto HP Multi-Agent System
"""
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from src.agents import (
    HpTuningAgent,
    TrainingAgent,
    PredictionAgent,
    SupervisorAgent
)
from src.utils.config import load_config, setup_langsmith
from src.utils.logger import get_logger


def print_header(title: str):
    """Print a formatted header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def print_section(title: str):
    """Print a section divider"""
    print("\n" + "-"*80)
    print(f"  {title}")
    print("-"*80 + "\n")


def run_hp_tuning_only(supervisor):
    """Run only hyperparameter tuning"""
    print_header("🔧 HYPERPARAMETER TUNING MODE")
    
    result = supervisor.invoke({
        "messages": [
            HumanMessage(content="Optimize the Random Forest hyperparameters to maximize AUC score. Run iterative experiments and save the best configuration.")
        ]
    })
    
    print_section("✅ HP Tuning Completed")
    print("Check logs/best_hyperparameters.json for the optimal configuration.")


def run_training_only(supervisor):
    """Run only model training (requires HP tuning to be completed first)"""
    print_header("🎯 MODEL TRAINING MODE")
    
    result = supervisor.invoke({
        "messages": [
            HumanMessage(content="Train the final Random Forest model using the best hyperparameters from HP tuning.")
        ]
    })
    
    print_section("✅ Training Completed")
    print("Model saved to logs/final_model.pkl")


def run_prediction_interactive(supervisor):
    """Interactive prediction mode"""
    print_header("🔮 INTERACTIVE PREDICTION MODE")
    print("Enter individual attributes to predict income level.")
    print("Type 'quit' to exit.\n")
    
    while True:
        print_section("Enter Individual's Information")
        
        try:
            # Get user input
            print("Enter 'quick' for a sample individual, or enter custom attributes:")
            choice = input("\nChoice (quick/custom/quit): ").strip().lower()
            
            if choice == 'quit':
                break
            elif choice == 'quick':
                # Sample individual
                prompt = """Predict income for this person:
- Age: 35
- Workclass: Private
- Education: Bachelors
- Education num: 13
- Marital status: Married-civ-spouse
- Occupation: Tech-support
- Relationship: Husband
- Race: White
- Sex: Male
- Capital gain: 0
- Capital loss: 0
- Hours per week: 40
- Native country: United-States"""
            else:
                # Custom input
                age = input("Age: ").strip()
                workclass = input("Workclass (e.g., Private, Self-emp-not-inc, Federal-gov): ").strip()
                education = input("Education (e.g., Bachelors, HS-grad, Masters): ").strip()
                education_num = input("Education-num (9-16): ").strip()
                marital_status = input("Marital status (e.g., Married-civ-spouse, Never-married): ").strip()
                occupation = input("Occupation (e.g., Tech-support, Exec-managerial, Sales): ").strip()
                relationship = input("Relationship (e.g., Husband, Not-in-family): ").strip()
                race = input("Race (e.g., White, Black, Asian-Pac-Islander): ").strip()
                sex = input("Sex (Male/Female): ").strip()
                capital_gain = input("Capital gain (usually 0): ").strip()
                capital_loss = input("Capital loss (usually 0): ").strip()
                hours_per_week = input("Hours per week: ").strip()
                native_country = input("Native country: ").strip()
                
                prompt = f"""Predict income for this person:
- Age: {age}
- Workclass: {workclass}
- Education: {education}
- Education num: {education_num}
- Marital status: {marital_status}
- Occupation: {occupation}
- Relationship: {relationship}
- Race: {race}
- Sex: {sex}
- Capital gain: {capital_gain}
- Capital loss: {capital_loss}
- Hours per week: {hours_per_week}
- Native country: {native_country}"""
            
            # Make prediction
            result = supervisor.invoke({
                "messages": [HumanMessage(content=prompt)]
            })
            
            print_section("Prediction Complete")
            
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            continue
        
        print("\n" + "-"*80)


def run_full_pipeline(supervisor):
    """Run complete pipeline: HP tuning → Training → Ready for predictions"""
    print_header("🚀 COMPLETE PIPELINE MODE")
    print("Running: HP Tuning → Training → Model Ready -> Predictions\n")
    run_prediction_interactive(supervisor)
    
    result = supervisor.invoke({
        "messages": [
            HumanMessage(content="Run the complete ML pipeline: First optimize hyperparameters, then train the final model.")
        ]
    })
    
    print_section("✅ Full Pipeline Completed")
    print("Your model is ready for predictions!")
    print("- Best hyperparameters: logs/best_hyperparameters.json")
    print("- Trained model: logs/final_model.pkl")


def visualize_all_graphs():
    """Visualize all agent graphs and save to logs directory"""
    print_header("📊 VISUALIZING AGENT GRAPHS")
    
    config = load_config()
    model = ChatOpenAI(model=config["openai_model"])
    checkpointer = MemorySaver()
    
    # Create logs/graphs directory
    import os
    os.makedirs('logs/graphs', exist_ok=True)
    
    try:
        # HP Tuning Agent
        print("Generating HP Tuning Agent graph...")
        hp_agent = HpTuningAgent(model=model, checkpointer=checkpointer, verbose=False)
        hp_agent.visualize_graph('logs/graphs/hp_tuning_agent.png')
        print("  ✅ Saved to logs/graphs/hp_tuning_agent.png")
        
        # Training Agent
        print("Generating Training Agent graph...")
        training_agent = TrainingAgent(model=model, checkpointer=checkpointer, verbose=False)
        training_agent.visualize_graph('logs/graphs/training_agent.png')
        print("  ✅ Saved to logs/graphs/training_agent.png")
        
        # Prediction Agent
        print("Generating Prediction Agent graph...")
        prediction_agent = PredictionAgent(model=model, checkpointer=checkpointer, verbose=False)
        prediction_agent.visualize_graph('logs/graphs/prediction_agent.png')
        print("  ✅ Saved to logs/graphs/prediction_agent.png")
        
        # Supervisor
        print("Generating Supervisor Agent graph...")
        supervisor = SupervisorAgent(
            model=model,
            hp_agent=hp_agent,
            training_agent=training_agent,
            prediction_agent=prediction_agent
        )
        supervisor_png = supervisor.graph.get_graph().draw_mermaid_png()
        with open('logs/graphs/supervisor_agent.png', 'wb') as f:
            f.write(supervisor_png)
        print("  ✅ Saved to logs/graphs/supervisor_agent.png")
        
        print_section("✅ All Graphs Generated")
        print("Graphs saved to logs/graphs/ directory:")
        print("  - hp_tuning_agent.png")
        print("  - training_agent.png")
        print("  - prediction_agent.png")
        print("  - supervisor_agent.png")
        
    except Exception as e:
        print(f"\n❌ Error generating graphs: {e}")
        print("Note: Graph visualization requires 'pygraphviz' or 'grandalf' package.")
        print("Install with: pip install grandalf")


def main():
    """Main entry point"""
    # Setup
    logger = get_logger("Main")
    config = load_config()
    
    # Setup LangSmith tracing
    setup_langsmith()
    
    # Initialize model
    model = ChatOpenAI(
        model=config["openai_model"],
        temperature=config["temperature"],
        max_tokens=config["max_tokens"]
    )
    
    checkpointer = MemorySaver()
    
    # Initialize agents
    logger.info("Initializing agents...")
    hp_agent = HpTuningAgent(model=model, checkpointer=checkpointer)
    training_agent = TrainingAgent(model=model, checkpointer=checkpointer)
    prediction_agent = PredictionAgent(model=model, checkpointer=checkpointer)
    
    # Initialize supervisor
    supervisor = SupervisorAgent(
        model=model,
        hp_agent=hp_agent,
        training_agent=training_agent,
        prediction_agent=prediction_agent
    )
    
    logger.info("All agents initialized successfully!")
    
    # Main menu
    while True:
        print_header("🤖 AUTO HP MULTI-AGENT SYSTEM")
        print("Choose a mode:")
        print("  1. 🔧 HP Tuning Only (Find best hyperparameters)")
        print("  2. 🎯 Training Only (Train model with best HP)")
        print("  3. 🔮 Interactive Prediction (Predict for individuals)")
        print("  4. 🚀 Full Pipeline (HP Tuning → Training → predictions)")
        print("  5. 📊 Custom Request (Talk to supervisor)")
        print("  6. 🎨 Visualize Agent Graphs (Save workflow diagrams)")
        print("  7. ❌ Exit")
        
        choice = input("\nEnter choice (1-7): ").strip()
        
        if choice == '1':
            run_hp_tuning_only(supervisor)
        elif choice == '2':
            run_training_only(supervisor)
        elif choice == '3':
            run_prediction_interactive(supervisor)
        elif choice == '4':
            run_full_pipeline(supervisor)
        elif choice == '5':
            print_header("💬 CUSTOM REQUEST MODE")
            request = input("Enter your request: ").strip()
            if request:
                result = supervisor.invoke({
                    "messages": [HumanMessage(content=request)]
                })
                print_section("✅ Request Completed")
        elif choice == '6':
            visualize_all_graphs()
        elif choice == '7':
            print("\n👋 Goodbye!\n")
            break
        else:
            print("\n❌ Invalid choice. Please enter 1-7.\n")


if __name__ == "__main__":
    main()
