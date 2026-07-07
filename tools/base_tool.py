from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple


class BaseTool(ABC):
    def __init__(self, name: str, description: str, parameters: Dict[str, Any]):
        self.name = name
        self.description = description
        self.parameters = parameters

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }

    @abstractmethod
    def run(self, **kwargs) -> Tuple[bool, Any, str]:
        raise NotImplementedError()
