"""
Base Agent Class
All agents inherit from this class to ensure consistent structure
"""
from abc import ABC, abstractmethod
from typing import Optional, List
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph
from langgraph.checkpoint.memory import MemorySaver
from .state import AgentState
from ..utils.logger import get_logger


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the Customer Analytics AI system.
    
    Each agent must implement:
    - _get_tools(): Return list of tools the agent can use
    - _make_graph(): Build the agent's workflow graph
    """
    
    def __init__(
        self, 
        model: BaseChatModel,
        checkpointer: Optional[MemorySaver] = None,
        verbose: bool = True
    ):
        """
        Initialize the base agent.
        
        Args:
            model: LLM model (e.g., ChatOpenAI)
            checkpointer: Memory saver for conversation history
            verbose: Whether to log detailed information
        """
        self.model = model
        self.checkpointer = checkpointer or MemorySaver()
        self.verbose = verbose
        self.logger = get_logger(self.__class__.__name__)
        
        # Build the agent graph
        self.graph = self._make_graph()
        
        if self.verbose:
            self.logger.info(f"{self.__class__.__name__} initialized successfully")
    
    @abstractmethod
    def _get_tools(self) -> List[BaseTool]:
        """
        Return the list of tools this agent can use.
        Must be implemented by each agent.
        
        Returns:
            List of LangChain tools
        """
        pass
    
    @abstractmethod
    def _make_graph(self) -> StateGraph:
        """
        Build the agent's workflow graph.
        Must be implemented by each agent.
        
        Returns:
            Compiled StateGraph
        """
        pass
    
    def invoke(self, state: dict, config: Optional[dict] = None) -> dict:
        """
        Run the agent synchronously.
        
        Args:
            state: Initial state dictionary
            config: Configuration including thread_id for memory
        
        Returns:
            Final state after agent execution
        """
        if self.verbose:
            self.logger.info(f"Invoking {self.__class__.__name__}")
        
        config = config or {"configurable": {"thread_id": "default"}}
        result = self.graph.invoke(state, config)
        
        if self.verbose:
            self.logger.info(f"{self.__class__.__name__} completed")
        
        return result
    
    async def ainvoke(self, state: dict, config: Optional[dict] = None) -> dict:
        """
        Run the agent asynchronously.
        
        Args:
            state: Initial state dictionary
            config: Configuration including thread_id for memory
        
        Returns:
            Final state after agent execution
        """
        if self.verbose:
            self.logger.info(f"Async invoking {self.__class__.__name__}")
        
        config = config or {"configurable": {"thread_id": "default"}}
        result = await self.graph.ainvoke(state, config)
        
        if self.verbose:
            self.logger.info(f"{self.__class__.__name__} async completed")
        
        return result
    
    def stream(self, state: dict, config: Optional[dict] = None):
        """
        Stream the agent's execution.
        
        Args:
            state: Initial state dictionary
            config: Configuration including thread_id for memory
        
        Yields:
            State updates as they happen
        """
        config = config or {"configurable": {"thread_id": "default"}}
        for chunk in self.graph.stream(state, config):
            yield chunk
    
    def visualize_graph(self, output_path: Optional[str] = None) -> bytes:
        """
        Visualize the agent's workflow graph using Mermaid.
        
        Args:
            output_path: Optional path to save the PNG image
        
        Returns:
            PNG image as bytes
        """
        try:
            # Generate Mermaid PNG
            png_data = self.graph.get_graph().draw_mermaid_png()
            
            # Save to file if path provided
            if output_path:
                with open(output_path, 'wb') as f:
                    f.write(png_data)
                self.logger.info(f"Graph visualization saved to {output_path}")
            
            return png_data
        except Exception as e:
            self.logger.error(f"Error visualizing graph: {e}")
            raise
    
    def display_graph(self):
        """
        Display the agent's workflow graph inline (Jupyter/IPython).
        Works in Jupyter notebooks and IPython environments.
        """
        try:
            from IPython.display import Image, display
            png_data = self.visualize_graph()
            display(Image(png_data))
        except ImportError:
            self.logger.warning("IPython not available. Use visualize_graph() to save PNG instead.")
            print("⚠️  IPython not available for inline display.")
            print("    Use agent.visualize_graph('output.png') to save the graph.")
        except Exception as e:
            self.logger.error(f"Error displaying graph: {e}")
            raise
