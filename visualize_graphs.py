"""
Visualize Agent Workflow Graphs

This script generates visual diagrams of all agent workflows using Mermaid.
Can be run standalone or imported into Jupyter notebooks for inline display.

Usage:
    # Save graphs to files
    python visualize_graphs.py

    # In Jupyter notebook
    from visualize_graphs import display_all_graphs_jupyter
    display_all_graphs_jupyter()
"""

import os
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from src.agents import (
    HpTuningAgent,
    TrainingAgent,
    PredictionAgent,
    SupervisorAgent
)
from src.utils.config import load_config


def visualize_graphs_to_files():
    """
    Generate and save all agent graph visualizations to logs/graphs/ directory.
    """
    print("="*80)
    print("  📊 GENERATING AGENT WORKFLOW VISUALIZATIONS")
    print("="*80 + "\n")
    
    # Setup
    config = load_config()
    model = ChatOpenAI(model=config["openai_model"])
    checkpointer = MemorySaver()
    
    # Create output directory
    os.makedirs('logs/graphs', exist_ok=True)
    
    graphs_generated = []
    
    try:
        # 1. HP Tuning Agent
        print("1️⃣  Generating HP Tuning Agent graph...")
        hp_agent = HpTuningAgent(model=model, checkpointer=checkpointer, verbose=False)
        hp_agent.visualize_graph('logs/graphs/hp_tuning_agent.png')
        graphs_generated.append("hp_tuning_agent.png")
        print("    ✅ Saved to logs/graphs/hp_tuning_agent.png\n")
        
        # 2. Training Agent
        print("2️⃣  Generating Training Agent graph...")
        training_agent = TrainingAgent(model=model, checkpointer=checkpointer, verbose=False)
        training_agent.visualize_graph('logs/graphs/training_agent.png')
        graphs_generated.append("training_agent.png")
        print("    ✅ Saved to logs/graphs/training_agent.png\n")
        
        # 3. Prediction Agent
        print("3️⃣  Generating Prediction Agent graph...")
        prediction_agent = PredictionAgent(model=model, checkpointer=checkpointer, verbose=False)
        prediction_agent.visualize_graph('logs/graphs/prediction_agent.png')
        graphs_generated.append("prediction_agent.png")
        print("    ✅ Saved to logs/graphs/prediction_agent.png\n")
        
        # 4. Supervisor Agent
        print("4️⃣  Generating Supervisor Agent graph...")
        supervisor = SupervisorAgent(
            model=model,
            hp_agent=hp_agent,
            training_agent=training_agent,
            prediction_agent=prediction_agent
        )
        supervisor_png = supervisor.graph.get_graph().draw_mermaid_png()
        with open('logs/graphs/supervisor_agent.png', 'wb') as f:
            f.write(supervisor_png)
        graphs_generated.append("supervisor_agent.png")
        print("    ✅ Saved to logs/graphs/supervisor_agent.png\n")
        
        # Summary
        print("="*80)
        print("  ✅ ALL GRAPHS GENERATED SUCCESSFULLY")
        print("="*80 + "\n")
        print("Graphs saved to logs/graphs/ directory:")
        for graph in graphs_generated:
            print(f"  • {graph}")
        print("\nYou can open these PNG files to view the agent workflows.")
        
        return True
        
    except ImportError as e:
        print(f"\n❌ Import Error: {e}")
        print("\nRequired packages missing. Install with:")
        print("  pip install grandalf")
        print("  OR")
        print("  pip install pygraphviz")
        return False
        
    except Exception as e:
        print(f"\n❌ Error generating graphs: {e}")
        print("\nTroubleshooting:")
        print("  1. Ensure you have 'grandalf' or 'pygraphviz' installed")
        print("  2. Check that all agents are properly configured")
        print("  3. Verify .env file has valid OPENAI_API_KEY")
        return False


def display_all_graphs_jupyter():
    """
    Display all agent graphs inline in Jupyter notebook.
    
    Usage in Jupyter:
        from visualize_graphs import display_all_graphs_jupyter
        display_all_graphs_jupyter()
    """
    try:
        from IPython.display import Image, display, Markdown
        
        # Setup
        config = load_config()
        model = ChatOpenAI(model=config["openai_model"])
        checkpointer = MemorySaver()
        
        # Display header
        display(Markdown("# 📊 Agent Workflow Visualizations"))
        
        # 1. HP Tuning Agent
        display(Markdown("## 🔧 HP Tuning Agent"))
        hp_agent = HpTuningAgent(model=model, checkpointer=checkpointer, verbose=False)
        hp_agent.display_graph()
        
        # 2. Training Agent
        display(Markdown("## 🎯 Training Agent"))
        training_agent = TrainingAgent(model=model, checkpointer=checkpointer, verbose=False)
        training_agent.display_graph()
        
        # 3. Prediction Agent
        display(Markdown("## 🔮 Prediction Agent"))
        prediction_agent = PredictionAgent(model=model, checkpointer=checkpointer, verbose=False)
        prediction_agent.display_graph()
        
        # 4. Supervisor Agent
        display(Markdown("## 🎭 Supervisor Agent"))
        supervisor = SupervisorAgent(
            model=model,
            hp_agent=hp_agent,
            training_agent=training_agent,
            prediction_agent=prediction_agent
        )
        supervisor_png = supervisor.graph.get_graph().draw_mermaid_png()
        display(Image(supervisor_png))
        
        display(Markdown("---\n✅ All agent graphs displayed successfully!"))
        
    except ImportError:
        print("⚠️  This function requires IPython/Jupyter.")
        print("    Run 'python visualize_graphs.py' to save graphs as PNG files instead.")
    except Exception as e:
        print(f"❌ Error: {e}")


def display_single_agent(agent_name: str):
    """
    Display a single agent graph in Jupyter.
    
    Args:
        agent_name: One of 'hp_tuning', 'training', 'prediction', 'supervisor'
    
    Usage in Jupyter:
        from visualize_graphs import display_single_agent
        display_single_agent('hp_tuning')
    """
    try:
        from IPython.display import Image, display, Markdown
        
        config = load_config()
        model = ChatOpenAI(model=config["openai_model"])
        checkpointer = MemorySaver()
        
        if agent_name.lower() == 'hp_tuning':
            display(Markdown("## 🔧 HP Tuning Agent"))
            agent = HpTuningAgent(model=model, checkpointer=checkpointer, verbose=False)
            agent.display_graph()
            
        elif agent_name.lower() == 'training':
            display(Markdown("## 🎯 Training Agent"))
            agent = TrainingAgent(model=model, checkpointer=checkpointer, verbose=False)
            agent.display_graph()
            
        elif agent_name.lower() == 'prediction':
            display(Markdown("## 🔮 Prediction Agent"))
            agent = PredictionAgent(model=model, checkpointer=checkpointer, verbose=False)
            agent.display_graph()
            
        elif agent_name.lower() == 'supervisor':
            display(Markdown("## 🎭 Supervisor Agent"))
            hp_agent = HpTuningAgent(model=model, checkpointer=checkpointer, verbose=False)
            training_agent = TrainingAgent(model=model, checkpointer=checkpointer, verbose=False)
            prediction_agent = PredictionAgent(model=model, checkpointer=checkpointer, verbose=False)
            supervisor = SupervisorAgent(model=model, hp_agent=hp_agent, 
                                        training_agent=training_agent, 
                                        prediction_agent=prediction_agent)
            supervisor_png = supervisor.graph.get_graph().draw_mermaid_png()
            display(Image(supervisor_png))
        else:
            print(f"❌ Unknown agent: {agent_name}")
            print("   Valid options: 'hp_tuning', 'training', 'prediction', 'supervisor'")
            
    except ImportError:
        print("⚠️  This function requires IPython/Jupyter.")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    # When run as script, save graphs to files
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║              AGENT WORKFLOW GRAPH VISUALIZATION TOOL                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

This tool generates visual diagrams of all agent workflows.

Graphs will be saved to: logs/graphs/

Requirements:
  - pip install grandalf (OR pip install pygraphviz)
  - Valid .env file with OPENAI_API_KEY

Press Enter to continue or Ctrl+C to cancel...
""")
    
    try:
        input()
        success = visualize_graphs_to_files()
        
        if success:
            print("\n" + "="*80)
            print("  🎉 SUCCESS!")
            print("="*80)
            print("\nTo use in Jupyter notebook:")
            print("  from visualize_graphs import display_all_graphs_jupyter")
            print("  display_all_graphs_jupyter()")
            print("\nOr display single agent:")
            print("  from visualize_graphs import display_single_agent")
            print("  display_single_agent('hp_tuning')")
            print()
        
    except KeyboardInterrupt:
        print("\n\n👋 Cancelled by user.\n")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}\n")
