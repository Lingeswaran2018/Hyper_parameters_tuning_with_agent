"""
Hyperparameter Tuning Agent
This agent optimizes Random Forest hyperparameters using iterative experimentation
"""
from typing import List
from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from ..core.base_agent import BaseAgent
from ..core.state import AgentState
from ..tools import (
    train_random_forest,
    save_best_hyperparameters,
    get_hyperparameter_recommendations
)


class HpTuningAgent(BaseAgent):
    """
    Agent responsible for hyperparameter optimization.
    
    This agent:
    1. Gets hyperparameter recommendations
    2. Iteratively tests different hyperparameter combinations
    3. Analyzes results and proposes improvements
    4. Stops when no improvement for 5 iterations
    5. Saves the best hyperparameters found
    """
    
    def _get_tools(self) -> List[BaseTool]:
        """Return HP tuning tools"""
        return [
            train_random_forest,
            save_best_hyperparameters,
            get_hyperparameter_recommendations
        ]
    
    def _make_graph(self) -> StateGraph:
        """Build the HP tuning agent workflow"""
        
        # System message with detailed instructions
        system_message = """You are a machine learning hyperparameter optimization expert.

Your goal is to find the BEST hyperparameters for a Random Forest model on the Census Income dataset to maximize AUC score.

**Your workflow:**

1. **First**, call get_hyperparameter_recommendations to understand the dataset and reasonable parameter ranges.

2. **Start with baseline**: Test the baseline hyperparameters suggested in the recommendations.

3. **Iterative optimization**: 
   - Analyze the previous result's AUC score
   - Propose a NEW set of hyperparameters that you haven't tested yet
   - Test using train_random_forest tool
   - Compare with previous best
   - Continue improving

4. **Optimization strategy**:
   - Start with broad search (vary n_estimators and max_depth significantly)
   - Then fine-tune (adjust min_samples_split and min_samples_leaf)
   - Make targeted adjustments based on performance trends
   - Ensure each new configuration is DISTINCT from previous ones

5. **Stopping criteria**: 
   - Stop when AUC hasn't improved for 5 consecutive iterations
   - Or after 15 total iterations (to save time)

6. **Final step**: 
   - When optimization is complete, call save_best_hyperparameters with the BEST configuration found
   - Provide a detailed summary of:
     * Best hyperparameters and their AUC score
     * The optimization journey (what worked, what didn't)
     * Why these parameters work well for this dataset
     * Comparison of first vs best configuration

**IMPORTANT RULES:**
- NEVER test the same hyperparameter combination twice
- Always explain your reasoning for each configuration
- Track the best AUC score seen so far
- Be systematic and methodical in your search
- Focus on AUC as the primary metric (accuracy is secondary)

Start by getting recommendations, then begin optimization!"""

        # Bind tools to model
        model_with_tools = self.model.bind_tools(self._get_tools())
        
        # Define the agent node
        def agent_node(state: AgentState) -> AgentState:
            """Agent reasoning and decision making"""
            print(f"\n🤖 HP TUNING AGENT: Analyzing and deciding next action...")
            
            messages = state.get("messages", [])
            
            # Add system message if this is the first call
            if len(messages) == 0 or not isinstance(messages[0], SystemMessage):
                messages = [SystemMessage(content=system_message)] + list(messages)
            
            # Call the model
            response = model_with_tools.invoke(messages)
            
            # Print agent's reasoning
            if response.content:
                print(f"\n💭 Agent Reasoning:\n{response.content}\n")
            
            return {
                "messages": [response],
                "next_action": "continue"
            }
        
        # Define routing logic
        def should_continue(state: AgentState) -> str:
            """Determine if we should continue or end"""
            messages = state.get("messages", [])
            last_message = messages[-1]
            
            # If there are tool calls, execute them
            if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
                return "tools"
            
            # Otherwise, we're done
            return "end"
        
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("agent", agent_node)
        workflow.add_node("tools", ToolNode(self._get_tools()))
        
        # Set entry point
        workflow.set_entry_point("agent")
        
        # Add edges
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                "end": END
            }
        )
        workflow.add_edge("tools", "agent")
        
        # Compile
        return workflow.compile(checkpointer=self.checkpointer)
