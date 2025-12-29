"""
Model and client configuration helpers for the RAG system.

This module provides a factory class (`LLMClient`) to instantiate appropriate clients 
for base chat or RAG flows using Local Ollama integrations.
"""
from llama_index.llms.ollama import Ollama
from typing import Literal
from src.config import Config

# --- LOCAL MODEL CONSTANTS ---
# These keys are kept for compatibility with your frontend dropdowns,
# but they will all map to your local model.
QWEN2_05B = "qwen2:0.5b"
DEFAULT_LOCAL_MODEL = "qwen2:0.5b"

class LLMClient:
    """
    Factory for obtaining Local LLM clients.
    """
    
    @staticmethod
    def get_client(model_name: str = DEFAULT_LOCAL_MODEL):
        """
        Instantiate and return a Local Ollama client.

        Args:
            model_name (str): The model tag to use (e.g., "qwen2:0.5b").
        
        Returns:
            Ollama: A configured LlamaIndex Ollama client instance.
        """
        # Ensure we are using the correct local model name even if frontend sends "llama-3.3-70b"
        target_model = DEFAULT_LOCAL_MODEL
        
        return Ollama(
            model=target_model, 
            base_url=Config.OLLAMA_BASE_URL, # Ensure this is added to src/config.py
            request_timeout=300.0,           # Extra time for CPU processing
            temperature=0.1,                 # Low temperature for factual RAG
            num_ctx=2048,                    # Reduced context window for faster processing
            num_predict=300,                 # Limit max tokens generated
            repeat_penalty=1.1               # Prevent repetition
        )

    # Simplified Task Mapper (All tasks go to the same local model)
    def map_task_to_client(self, task: str, model: str):
        return self.get_client(model)