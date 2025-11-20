"""
Training Agent
This agent trains the final model using optimized hyperparameters
"""
from typing import List
from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from ..core.base_agent import BaseAgent
from ..core.state import AgentState
from ..tools import (
    load_best_hyperparameters,
    train_final_model,
    get_model_performance
)


class TrainingAgent(BaseAgent):
    """
    Agent responsible for training the final production model.
    
    This agent:
    1. Loads the best hyperparameters from HP optimization
    2. Trains the final model on full training data
    3. Evaluates model performance
    4. Saves the trained model for predictions
    """
    
    def _get_tools(self) -> List[BaseTool]:
        """Return training tools"""
        return [
            load_best_hyperparameters,
            train_final_model,
            get_model_performance
        ]
    
    def _make_graph(self) -> StateGraph:
        """Build the training agent workflow"""
        
        system_message = """You are a machine learning training specialist.

Your goal is to train the FINAL production-ready Random Forest model using the optimized hyperparameters.

**Your workflow:**

1. **Load best hyperparameters**: 
   - Call load_best_hyperparameters to get the optimal configuration from HP tuning
   - If not found, use sensible defaults and warn the user

2. **Train the final model**:
   - Call train_final_model with the best hyperparameters
   - This trains on the full training set and saves the model
   - Note the training time and performance metrics

3. **Evaluate performance**:
   - Call get_model_performance to get detailed metrics
   - Analyze the results (AUC, accuracy, precision, recall for both classes)

4. **Provide summary**:
   - Report the final model performance
   - Confirm the model is saved and ready for predictions
   - Highlight any concerns or recommendations
   - Compare training vs test performance

**Key points:**
- This is the FINAL model that will be used for predictions
- Ensure all metrics are clearly reported
- Confirm model files are saved successfully
- Provide clear confirmation when training is complete

Begin by loading the best hyperparameters!"""

        model_with_tools = self.model.bind_tools(self._get_tools())
        
        def agent_node(state: AgentState) -> AgentState:
            """Agent reasoning and decision making"""
            print(f"\n🤖 TRAINING AGENT: Processing request...")
            
            messages = state.get("messages", [])
            
            if len(messages) == 0 or not isinstance(messages[0], SystemMessage):
                messages = [SystemMessage(content=system_message)] + list(messages)
            
            response = model_with_tools.invoke(messages)
            
            if response.content:
                print(f"\n💭 Agent Reasoning:\n{response.content}\n")
            
            return {
                "messages": [response],
                "next_action": "continue"
            }
        
        def should_continue(state: AgentState) -> str:
            """Determine if we should continue or end"""
            messages = state.get("messages", [])
            last_message = messages[-1]
            
            if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
                return "tools"
            
            return "end"
        
        # Create the graph
        workflow = StateGraph(AgentState)
        
        workflow.add_node("agent", agent_node)
        workflow.add_node("tools", ToolNode(self._get_tools()))
        
        workflow.set_entry_point("agent")
        
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                "end": END
            }
        )
        workflow.add_edge("tools", "agent")
        
        return workflow.compile(checkpointer=self.checkpointer)
