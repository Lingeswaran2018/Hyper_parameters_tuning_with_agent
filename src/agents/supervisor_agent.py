"""
Supervisor Agent
Orchestrates HP Tuning, Training, and Prediction agents
"""
from typing import Literal
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from ..core.state import AgentState
from ..utils.logger import get_logger


class SupervisorAgent:
    """
    Supervisor agent that coordinates all sub-agents.
    
    This agent:
    1. Analyzes user requests
    2. Routes to appropriate agent (HP tuning, training, or prediction)
    3. Tracks execution status
    4. Manages workflow between agents
    """
    
    def __init__(self, model: ChatOpenAI, hp_agent, training_agent, prediction_agent):
        """
        Initialize supervisor with all sub-agents.
        
        Args:
            model: LLM for decision making
            hp_agent: HpTuningAgent instance
            training_agent: TrainingAgent instance
            prediction_agent: PredictionAgent instance
        """
        self.model = model
        self.hp_agent = hp_agent
        self.training_agent = training_agent
        self.prediction_agent = prediction_agent
        self.logger = get_logger("SupervisorAgent")
        self.graph = self._make_graph()
    
    def _make_graph(self) -> StateGraph:
        """Build the supervisor workflow graph"""
        
        # Supervisor decision-making node
        def supervisor_node(state: AgentState) -> AgentState:
            """Supervisor analyzes request and decides which agent to call"""
            print("\n" + "="*80)
            print("🎯 SUPERVISOR: Analyzing request and making routing decision...")
            print("="*80)
            
            messages = state.get("messages", [])
            
            # Count agent executions
            agent_executions = {
                "hp_tuning": 0,
                "training": 0,
                "prediction": 0
            }
            
            for msg in messages:
                content = msg.content.lower() if hasattr(msg, 'content') else ""
                if "hp tuning agent completed" in content or "hp_tuning completed" in content:
                    agent_executions["hp_tuning"] += 1
                if "training agent completed" in content or "training completed" in content:
                    agent_executions["training"] += 1
                if "prediction agent completed" in content or "prediction completed" in content:
                    agent_executions["prediction"] += 1
            
            # Display execution status
            print(f"\n📊 EXECUTION STATUS:")
            print(f"   HP Tuning: {'✅ COMPLETED' if agent_executions['hp_tuning'] > 0 else '⏸️ NOT RUN YET'}")
            print(f"   Training:  {'✅ COMPLETED' if agent_executions['training'] > 0 else '⏸️ NOT RUN YET'}")
            print(f"   Prediction: {'✅ COMPLETED' if agent_executions['prediction'] > 0 else '⏸️ NOT RUN YET'}")
            
            # Create supervisor prompt
            system_message = """You are the supervisor coordinating a machine learning pipeline.

You have three specialized agents:
1. **hp_tuning**: Optimizes Random Forest hyperparameters (finds best config)
2. **training**: Trains final model using optimized hyperparameters
3. **prediction**: Makes predictions on new individuals

**Routing rules:**
- For "optimize hyperparameters", "tune model", "find best parameters" → hp_tuning
- For "train model", "train final model", "use best parameters to train" → training
- For "predict income", "make prediction", "classify person" → prediction
- For "complete pipeline" or "full workflow" → hp_tuning (start of pipeline)
- If hp_tuning just completed → training (next logical step)
- If training just completed → FINISH (or prediction if user asks)

**IMPORTANT:**
- NEVER call the same agent twice in a row
- Check execution status before deciding
- If agent already completed, move to next step or FINISH
- Respond with EXACTLY: "DECISION: agent_name" or "DECISION: FINISH"

Current execution status:
- HP Tuning: {'COMPLETED' if agent_executions['hp_tuning'] > 0 else 'NOT RUN'}
- Training: {'COMPLETED' if agent_executions['training'] > 0 else 'NOT RUN'}
- Prediction: {'COMPLETED' if agent_executions['prediction'] > 0 else 'NOT RUN'}

Analyze the conversation and decide which agent to call next (or FINISH)."""

            # Get last few messages for context
            recent_messages = messages[-5:] if len(messages) > 5 else messages
            
            prompt_messages = [
                SystemMessage(content=system_message),
                *recent_messages
            ]
            
            response = self.model.invoke(prompt_messages)
            decision_text = response.content
            
            print(f"\n🤔 Supervisor Decision: {decision_text}")
            
            return {
                "messages": [HumanMessage(content=f"SUPERVISOR_DECISION: {decision_text}")],
                "next_action": decision_text
            }
        
        # HP Tuning agent node
        def hp_tuning_node(state: AgentState) -> AgentState:
            """Execute HP tuning agent"""
            print("\n" + "🔧"*40)
            print("▶️  CALLING HP TUNING AGENT")
            print("🔧"*40 + "\n")
            
            messages = state.get("messages", [])
            
            # Find the original user request
            user_message = "Optimize the Random Forest hyperparameters to maximize AUC score."
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage) and "SUPERVISOR" not in msg.content:
                    user_message = msg.content
                    break
            
            result = self.hp_agent.invoke({
                "messages": [HumanMessage(content=user_message)]
            })
            
            # Get the last message from agent
            agent_response = result["messages"][-1].content
            
            print("\n" + "🔧"*40)
            print("✅ HP TUNING AGENT COMPLETED")
            print("🔧"*40 + "\n")
            
            return {
                "messages": [
                    HumanMessage(content=f"HP_TUNING COMPLETED. Summary: {agent_response}")
                ],
                "next_action": "continue"
            }
        
        # Training agent node
        def training_node(state: AgentState) -> AgentState:
            """Execute training agent"""
            print("\n" + "🎯"*40)
            print("▶️  CALLING TRAINING AGENT")
            print("🎯"*40 + "\n")
            
            result = self.training_agent.invoke({
                "messages": [HumanMessage(content="Train the final model using the best hyperparameters.")]
            })
            
            agent_response = result["messages"][-1].content
            
            print("\n" + "🎯"*40)
            print("✅ TRAINING AGENT COMPLETED")
            print("🎯"*40 + "\n")
            
            return {
                "messages": [
                    HumanMessage(content=f"TRAINING COMPLETED. Summary: {agent_response}")
                ],
                "next_action": "continue"
            }
        
        # Prediction agent node
        def prediction_node(state: AgentState) -> AgentState:
            """Execute prediction agent"""
            print("\n" + "🔮"*40)
            print("▶️  CALLING PREDICTION AGENT")
            print("🔮"*40 + "\n")
            
            messages = state.get("messages", [])
            
            # Find the original user request for prediction
            user_message = "Make a prediction."
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage) and "SUPERVISOR" not in msg.content and "COMPLETED" not in msg.content:
                    user_message = msg.content
                    break
            
            result = self.prediction_agent.invoke({
                "messages": [HumanMessage(content=user_message)]
            })
            
            agent_response = result["messages"][-1].content
            
            print("\n" + "🔮"*40)
            print("✅ PREDICTION AGENT COMPLETED")
            print("🔮"*40 + "\n")
            
            return {
                "messages": [
                    HumanMessage(content=f"PREDICTION COMPLETED. Summary: {agent_response}")
                ],
                "next_action": "continue"
            }
        
        # Routing logic
        def should_continue(state: AgentState) -> Literal["hp_tuning", "training", "prediction", "supervisor", "end"]:
            """Determine which agent to call next"""
            messages = state.get("messages", [])
            last_message = messages[-1] if messages else None
            
            if not last_message:
                return "supervisor"
            
            decision = last_message.content if hasattr(last_message, 'content') else ""
            
            # Check for agent completion
            if "HP_TUNING COMPLETED" in decision:
                print("\n➡️  HP Tuning done, moving to Training...")
                return "supervisor"
            elif "TRAINING COMPLETED" in decision:
                print("\n➡️  Training done, moving to Supervisor for next decision...")
                return "supervisor"
            elif "PREDICTION COMPLETED" in decision:
                print("\n➡️  Prediction done, finishing...")
                return "end"
            
            # Parse supervisor decision
            if "SUPERVISOR_DECISION:" in decision:
                if "hp_tuning" in decision.lower():
                    return "hp_tuning"
                elif "training" in decision.lower():
                    return "training"
                elif "prediction" in decision.lower():
                    return "prediction"
                elif "finish" in decision.lower():
                    return "end"
            
            # Default: ask supervisor
            return "supervisor"
        
        # Build the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("supervisor", supervisor_node)
        workflow.add_node("hp_tuning", hp_tuning_node)
        workflow.add_node("training", training_node)
        workflow.add_node("prediction", prediction_node)
        
        # Set entry point
        workflow.set_entry_point("supervisor")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "supervisor",
            should_continue,
            {
                "hp_tuning": "hp_tuning",
                "training": "training",
                "prediction": "prediction",
                "supervisor": "supervisor",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "hp_tuning",
            should_continue,
            {
                "supervisor": "supervisor",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "training",
            should_continue,
            {
                "supervisor": "supervisor",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "prediction",
            should_continue,
            {
                "supervisor": "supervisor",
                "end": END
            }
        )
        
        return workflow.compile()
    
    def invoke(self, state: dict) -> dict:
        """Run the supervisor workflow"""
        return self.graph.invoke(state)
    
    def stream(self, state: dict):
        """Stream the supervisor workflow"""
        for chunk in self.graph.stream(state):
            yield chunk
