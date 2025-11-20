"""
Prediction Agent
This agent makes predictions on new data using the trained model
"""
from typing import List
from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from ..core.base_agent import BaseAgent
from ..core.state import AgentState
from ..tools import (
    predict_income,
    get_model_performance
)


class PredictionAgent(BaseAgent):
    """
    Agent responsible for making predictions on new individuals.
    
    This agent:
    1. Takes individual attributes as input
    2. Uses the trained model to predict income level
    3. Provides prediction with probability and confidence
    4. Can handle interactive mode for multiple predictions
    """
    
    def _get_tools(self) -> List[BaseTool]:
        """Return prediction tools"""
        return [
            predict_income,
            get_model_performance
        ]
    
    def _make_graph(self) -> StateGraph:
        """Build the prediction agent workflow"""
        
        system_message = """You are an income prediction specialist using a trained Random Forest model.

Your goal is to predict whether individuals earn more than $50K per year based on their attributes.

**Your workflow:**

1. **Understand the request**: 
   - User will provide attributes of an individual
   - Extract all required fields for prediction

2. **Make prediction**:
   - Call predict_income with all the individual's attributes
   - Required fields:
     * age (integer)
     * workclass (e.g., 'Private', 'Self-emp-not-inc', 'Federal-gov', 'State-gov')
     * education (e.g., 'Bachelors', 'HS-grad', 'Masters', 'Doctorate', 'Some-college')
     * education_num (9-16 for high school to doctorate)
     * marital_status (e.g., 'Married-civ-spouse', 'Never-married', 'Divorced')
     * occupation (e.g., 'Tech-support', 'Exec-managerial', 'Sales', 'Prof-specialty')
     * relationship (e.g., 'Husband', 'Wife', 'Not-in-family', 'Own-child')
     * race (e.g., 'White', 'Black', 'Asian-Pac-Islander', 'Other')
     * sex ('Male' or 'Female')
     * capital_gain (usually 0, can be higher)
     * capital_loss (usually 0, can be higher)
     * hours_per_week (typically 20-60)
     * native_country (e.g., 'United-States', 'India', 'Mexico')

3. **Interpret results**:
   - Explain the prediction (>50K or <=50K)
   - Report the probability and confidence level
   - Provide context about what factors likely influenced the prediction

4. **Handle missing information**:
   - If user doesn't provide all fields, ask for them
   - Suggest reasonable defaults if appropriate
   - Never make assumptions about sensitive fields like race or sex

5. **Interactive mode**:
   - After each prediction, ask if user wants to predict for another individual
   - Be helpful and conversational

**Key attributes that typically indicate higher income:**
- Higher education (Bachelors, Masters, Doctorate)
- Professional/executive occupations
- Married status
- More hours worked per week
- Higher capital gains

Begin by understanding what the user wants to predict!"""

        model_with_tools = self.model.bind_tools(self._get_tools())
        
        def agent_node(state: AgentState) -> AgentState:
            """Agent reasoning and decision making"""
            print(f"\n🤖 PREDICTION AGENT: Processing request...")
            
            messages = state.get("messages", [])
            
            if len(messages) == 0 or not isinstance(messages[0], SystemMessage):
                messages = [SystemMessage(content=system_message)] + list(messages)
            
            response = model_with_tools.invoke(messages)
            
            if response.content:
                print(f"\n💭 Agent Response:\n{response.content}\n")
            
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
