from typing import Dict, override, Tuple

from .base_tool import BaseTool


TOOL_NAME = "finished"


class Finished(BaseTool):
    def __init__(self):
        description = """Call this tool only when the task is complete."""
        parameters = {
            "type": "object",
            "properties": {
                "task_finished": {
                    "type": "boolean",
                    "description": "Whether your task is successfully finished."
                }
            },
            "required": ["task_finished"],
        }
        super().__init__(TOOL_NAME, description, parameters)

    @override
    def run(self, task_finished: bool) -> Tuple[bool, Dict, str]:
        return True, {"task_finished": task_finished}, ""
