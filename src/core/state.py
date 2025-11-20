"""
Base Agent State Management
Defines the state structure that flows through all agents
"""
from typing import TypedDict, Annotated, Sequence, Optional
from langchain_core.messages import BaseMessage
import operator


class AgentState(TypedDict):
    """
    State definition for all agents in the system.
    
    Attributes:
        messages: Conversation history between user and agent
        data: Current dataset being processed (dict representation of DataFrame)
        file_path: Path to current data file
        file_metadata: Information about loaded files (size, type, columns, etc.)
        hyperparameters: Current or best hyperparameters being used
        model_performance: Performance metrics of trained model
        next_action: What the agent should do next
        error: Error message if something went wrong
    """
    # Messages are appended (accumulated)
    messages: Annotated[Sequence[BaseMessage], operator.add]
    
    # Data holds the current dataset
    data: Optional[dict]
    
    # File information
    file_path: Optional[str]
    file_metadata: Optional[dict]
    
    # HP Optimization specific
    hyperparameters: Optional[dict]
    model_performance: Optional[dict]
    
    # Control flow
    next_action: Optional[str]
    
    # Error handling
    error: Optional[str]

