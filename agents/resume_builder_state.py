from typing import Any, Dict, List, Optional
from uuid import uuid4
from datetime import datetime, timezone

from pydantic import Field

from pyagenity.state import AgentState
from pyagenity.utils import Message
from pyagenity.utils.constants import START
from pyagenity.state.execution_state import ExecutionState as ExecMeta


class ResumeBuilderState(AgentState):
    """Custom state container for the resume builder graph."""
    jd_summary: Optional[str] = None
    # Full raw resume data per section (strings, lists, dicts allowed)
    resume_sections: Dict[str, Any] = Field(default_factory=dict)
    section_objects: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    pending_section_updates: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    current_section: Optional[str] = None
    src_node: Optional[str] = None
    section_done: Dict[str, bool] = Field(default_factory=lambda: {s: False for s in ["skills", "experiences", "education", "projects"]})
    context: List[Message] = Field(default_factory=list)
    context_summary: Optional[str] = None
    execution_meta: ExecMeta = Field(default_factory=lambda: ExecMeta(current_node=START))

    def make_message(self, role: str, content: str) -> Message:
        msg_dict = {
            "message_id": str(uuid4()),
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            return Message(**msg_dict)
        except Exception as e:  # pragma: no cover - defensive
            print(f"Warning: Failed to create Message: {e}. Using fallback object.")
            m = Message.__new__(Message)
            for k, v in msg_dict.items():
                setattr(m, k, v)
            return m

    # def __post_init__(self):
    #     """Post-initialization to ensure default values are set correctly."""
    #     # Ensure current_section is initialized if not provided and all_sections is not empty
    #     if not self.current_section and self.all_sections:
    #         self.current_section = self.all_sections[0]
    #     # Ensure execution_meta is properly initialized if it's not already
    #     if self.execution_meta is None:
    #          from pyagenity.state.execution_state import ExecutionState as ExecMeta
    #          self.execution_meta = ExecMeta(current_node=START)
    #     elif self.execution_meta.current_node == START and self.all_sections:
    #          # If starting fresh, set the initial current_node
    #          self.execution_meta.set_current_node(self.all_sections[0])




    # def update_section_progress(self, section: str, score: float, missing_reqs: list[str]):
    #     """Updates the state with feedback for a specific section."""
    #     self.section_scores[section] = score
    #     self.missing_requirements_for_section = missing_requirements
    #     if score >= 0.9: # Example threshold for completion
    #         self.completed_sections.add(section)
    #     print(f"Updated state for section '{section}': Score={score}, Missing={missing_reqs}")

    # def get_next_section(self) -> str | None:
    #     """Determines the next section to process."""
    #     if not self.all_sections:
    #         return None # No sections defined

    #     current_index = -1
    #     if self.current_section in self.all_sections:
    #         current_index = self.all_sections.index(self.current_section)

    #     next_index = current_index + 1
    #     if next_index < len(self.all_sections):
    #         return self.all_sections[next_index]
    #     else:
    #         return None # All sections processed

    # def set_user_choice(self, choice: str):
    #     """Records the user's choice for the current section."""
    #     self.user_choice_for_section = choice
    #     print(f"User choice for '{self.current_section}': {choice}")

