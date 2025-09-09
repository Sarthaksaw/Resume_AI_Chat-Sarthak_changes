"""Graph construction and interactive runner for the resume assistant.

This module wires together:
  * A routing node (LLM driven) that decides which resume section to enter
  * Simple placeholder section nodes (skills, experiences, education, projects)
  * A lightweight terminal chat loop that supports assistant-first greeting

Readability goals:
  - Eliminate duplicate section node logic via a factory
  - Provide clear constants & helper functions
  - Keep state continuity (context + section objects) while resetting execution metadata each turn
  - Trim chat history to avoid unbounded growth
"""

from typing import Any, Dict, List, Callable, Optional
import json
import re
from uuid import uuid4

from pyagenity.graph import StateGraph, CompiledGraph
from pyagenity.utils import Message, END, START, CallbackManager, DependencyContainer
from pyagenity.checkpointer import InMemoryCheckpointer
from pyagenity.publisher import ConsolePublisher

from agents.resume_builder_state import ResumeBuilderState
from agents.general_chat_section_routing import (
    general_chat_and_section_routing,
    safe_extract_text,
    maybe_print_usage,
    LLM_MODEL,
    GOOGLE_API_KEY,
    OFFLINE_MODE,
)
from litellm import acompletion

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

SECTION_NAMES = [
    "skills",
    "experiences",
    "education",
    "projects",
    "summary",
    "contact",
    "certificates",
    "publications",
    "languages",
    "recommendations",
    "custom",
]
MAX_MESSAGES = 30  # Hard cap on stored messages passed to the graph each turn
RECURSION_LIMIT = 50  # Safety cap for graph internal step traversals


# ---------------------------------------------------------------------------
ALIGNMENT_TARGET = 90

SECTION_ROUTE_PATTERNS = {
    "skills": ["/skills", "go to skills", "switch to skills"],
    "experiences": ["/experiences", "go to experiences", "switch to experiences", "experience section"],
    "education": ["/education", "go to education", "education section"],
    "projects": ["/projects", "go to projects", "project section"],
}

def detect_direct_routing(text: str) -> Optional[str]:
    t = text.lower()
    for sec, pats in SECTION_ROUTE_PATTERNS.items():
        if any(p in t for p in pats):
            return sec
    return None

async def call_section_llm(section: str, state: ResumeBuilderState, user_input: str) -> Dict[str, Any]:
    """LLM call for section improvement; returns parsed JSON or fallback."""
    section_raw = None
    if state.resume_sections:
        section_raw = state.resume_sections.get(section)
    if isinstance(section_raw, list):
        section_raw_text = "\n".join(map(str, section_raw))
    else:
        section_raw_text = section_raw or "(empty)"
    sec_obj = state.section_objects.get(section, {})

    ai_messages = []
    human_messages = []
    
    # Go through context in reverse to get the most recent messages
    for msg in reversed(state.context):
        if msg.role == 'assistant' and len(ai_messages) < 5:
            ai_messages.insert(0, msg.content)
        elif msg.role == 'user' and len(human_messages) < 5:
            human_messages.insert(0, msg.content)
        
        # Stop if we've collected enough messages
        if len(ai_messages) >= 5 and len(human_messages) >= 5:
            break



    payload = {
        "jd_summary": state.jd_summary or "",
        "section_name": section,
        "current_section_content": section_raw_text,
        "section_object": sec_obj,
        "user_input": user_input,
        "pending_update": state.pending_section_updates.get(section, {}),
        "instructions": (
            "PHASED WORKFLOW: 1) If no pending_update and user did NOT supply new content, action='suggest' with a few concise improvement suggestions and clarifying question. "
            "2) If user responds with details answering your question or provides new bullet/content, produce updated_section and set action='refine' (or 'accept' only if user explicitly approves). "
            "3) Only set action='accept' when the user explicitly confirms (phrases: 'yes apply', 'looks good', 'accept', 'save'). "
            "4) Only adjust alignment_score / missing_requirements AFTER accept or refine. If just suggesting, leave them same. "
            "5) If user asks to move to another section or general chat, use action='route' and populate 'route'. Use 'general_chat' for returning to the routing node. "
            "6) When missing_requirements empty AND alignment_score >= 90 -> you may set action='done'. "
            "Return ONLY JSON."),
        "allowed_routes": SECTION_NAMES + ["general_chat"],
        "conversation_context": {
            "ai_messages": ai_messages,
            "human_messages": human_messages
        },
    }

    system_prompt = (
        "You are a resume section improvement agent. Respond ONLY valid JSON. Keys: action (suggest|refine|accept|route|done), "
        "assistant_message (required), updated_section (string when refine/accept/done), diff (optional), alignment_score (int only after accept/refine/done), "
        "missing_requirements (list only after accept/refine/done), recommended_question (optional), route (one of allowed_routes). "
        "NEVER include updated_section when merely suggesting unless user gave concrete new info. Keep assistant_message concise, no markdown." )

    if OFFLINE_MODE:
        return {
            "action": "suggest",
            "assistant_message": f"(Offline) Suggested improvement for {section}: add quantified impact and missing items.",
            "updated_section": section_raw_text,
            "alignment_score": sec_obj.get("alignment_score", 50),
            "missing_requirements": sec_obj.get("missing_requirements", []),
            "recommended_question": sec_obj.get("recommended_question"),
        }

    extra = {}
    if GOOGLE_API_KEY:
        extra["api_key"] = GOOGLE_API_KEY
    user_json = json.dumps(payload, ensure_ascii=False)
    try:
        resp = await acompletion(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_json}],
            max_completion_tokens=400,
        )
        maybe_print_usage(resp, f"section_{section}")
        raw = safe_extract_text(resp) or "{}"
    except Exception as e:  # pragma: no cover
        return {"action": "suggest", "assistant_message": f"(LLM error) {e}", "updated_section": section_raw_text}
    m = re.search(r"(\{[\s\S]*\})", raw)
    if not m:
        return {"action": "suggest", "assistant_message": raw.strip()[:400], "updated_section": section_raw_text}
    try:
        return json.loads(m.group(1))
    except Exception:
        return {"action": "suggest", "assistant_message": raw.strip()[:400], "updated_section": section_raw_text}

def create_section_node(section: str) -> Callable:
    """Create an async node implementing improvement workflow for a section."""
    async def _node(state: ResumeBuilderState, config: Dict[str, Any]) -> ResumeBuilderState:
        print(f"\n--- Entering {section.capitalize()} Section ---")
        state.src_node = state.current_section
        # Determine last user input
        user_msg = next((m for m in reversed(state.context) if getattr(m, "role", "") == "user"), None)
        user_text = getattr(user_msg, "content", "") if user_msg else ""

        # Direct routing commands
        if user_text:
            direct = detect_direct_routing(user_text)
            if direct and direct != section:
                state.current_section = direct
                state.context.append(state.make_message("assistant", json.dumps({"route": direct, "note": "Switching section"})))
                return state
            if any(kw in user_text.lower() for kw in ["/exit", "back to chat", "general chat", "leave section"]):
                state.current_section = None
                state.context.append(state.make_message("assistant", "Leaving section. Back to general analysis."))
                return state

        # Call LLM for improvement suggestion / decision
        result = await call_section_llm(section, state, user_text)
        print(f"LLM raw result: {result}")
        action = result.get("action")
        updated_section = result.get("updated_section")
        missing = result.get("missing_requirements")
        score = result.get("alignment_score")
        rec_q = result.get("recommended_question")
        route_to = result.get("route")
        assistant_message = result.get("assistant_message") or "(No message)"
        diff_text = result.get("diff")
        # Stage vs apply logic
        so = state.section_objects.get(section, {"section_name": section})
        if action == "suggest":
            # Only store pending suggestions if updated_section present, don't mutate score yet
            if updated_section:
                state.pending_section_updates[section] = {"candidate": updated_section, "diff": diff_text}
        elif action in {"refine", "accept", "done"}:
            # Apply accepted/refined content (fall back to pending if missing updated_section)
            final_content = updated_section or state.pending_section_updates.get(section, {}).get("candidate")
            if final_content:
                state.resume_sections[section] = final_content
                state.pending_section_updates.pop(section, None)
            # After apply, update metrics if provided
            if isinstance(score, (int, float)):
                so["alignment_score"] = score
            if isinstance(missing, list):
                so["missing_requirements"] = missing
            if rec_q is not None:
                so["recommended_question"] = rec_q
            state.section_objects[section] = so
        elif action == "route":
            # No content mutation here
            pass

        # Append pending preview diff if present and action was suggest
        if action == "suggest" and section in state.pending_section_updates:
            stored = state.pending_section_updates[section]
            if stored.get("diff") and "Diff:" not in assistant_message:
                assistant_message += f"\n(Pending Diff Preview) {stored['diff'][:400]}"

        # Routing decisions (including general chat)
        if action == "route" and route_to:
            if route_to == "general_chat":
                state.current_section = None
            elif route_to in SECTION_NAMES and route_to != section:
                state.current_section = route_to
            state.context.append(state.make_message("assistant", assistant_message))
            return state

        # If section aligned enough, propose next step options
        aligned = so.get("alignment_score", 0) >= ALIGNMENT_TARGET and not so.get("missing_requirements")
        if aligned and action in {"refine", "accept", "done"}:
            assistant_message += "\nSection aligned (>=90 & no gaps). Respond '/exit' to leave, name another section (e.g. /projects), or add more enhancements.";
            if action == "done":
                state.current_section = None

        # Build a concise diff output if provided
        if diff_text:
            assistant_message += f"\nDiff: {diff_text[:500]}"

        state.context.append(state.make_message("assistant", assistant_message))
        # Keep user in section unless done or explicitly exited
        if action in {"accept", "refine", "suggest"} and not aligned:
            state.current_section = section
        elif aligned and action != "done":
            state.current_section = section  # still allow more tweaks
        return state

    return _node


# Build concrete section nodes
skills_section_node = create_section_node("skills")
experiences_section_node = create_section_node("experiences")
education_section_node = create_section_node("education")
projects_section_node = create_section_node("projects")
summary_section_node = create_section_node("summary")
contact_section_node = create_section_node("contact")
certificates_section_node = create_section_node("certificates")
publications_section_node = create_section_node("publications")
languages_section_node = create_section_node("languages")
recommendations_section_node = create_section_node("recommendations")
custom_section_node = create_section_node("custom")


def build_resume_graph(
    checkpointer: InMemoryCheckpointer[ResumeBuilderState] | None = None,
    publisher: ConsolePublisher | None = None,
    dependency_container: DependencyContainer | None = None,
    callback_manager: CallbackManager | None = None,
    initial_state: ResumeBuilderState | None = None,
) -> CompiledGraph[ResumeBuilderState]:
    """Build & compile the resume assistant graph with routing + section nodes.

    Parameters:
        initial_state: If provided, this pre-populated state (with jd_summary, section_objects,
            resume_sections, etc.) is used instead of a fresh blank state.
    """
    print("Building the resume builder graph...")

    checkpointer = checkpointer or InMemoryCheckpointer[ResumeBuilderState]()
    publisher = publisher or ConsolePublisher()
    dependency_container = dependency_container or DependencyContainer()
    callback_manager = callback_manager or CallbackManager()

    graph = StateGraph[ResumeBuilderState](
        state=initial_state or ResumeBuilderState(),
        publisher=publisher,
        dependency_container=dependency_container,
    )

    # Core routing node (LLM decides current_section)
    graph.add_node("AnalyzeUserQuery", general_chat_and_section_routing)
    # Section nodes (standard + extended)
    graph.add_node("SkillsSection", skills_section_node)
    graph.add_node("ExperiencesSection", experiences_section_node)
    graph.add_node("EducationSection", education_section_node)
    graph.add_node("ProjectsSection", projects_section_node)
    graph.add_node("SummarySection", summary_section_node)
    graph.add_node("ContactSection", contact_section_node)
    graph.add_node("CertificatesSection", certificates_section_node)
    graph.add_node("PublicationsSection", publications_section_node)
    graph.add_node("LanguagesSection", languages_section_node)
    graph.add_node("RecommendationsSection", recommendations_section_node)
    graph.add_node("CustomSection", custom_section_node)

    graph.set_entry_point("AnalyzeUserQuery")

    def route_to_section(state: ResumeBuilderState, **_: Any) -> str:
        if getattr(state, "src_node", None) == state.current_section:
            return END
        if state.current_section == None:
            return "general_chat"

        if state.current_section in SECTION_NAMES:
            print(f"Routing to section: {state.current_section}")
            return state.current_section
        return END

    graph.add_conditional_edges(
        "AnalyzeUserQuery",
        route_to_section,
        {
            "skills": "SkillsSection",
            "experiences": "ExperiencesSection",
            "education": "EducationSection",
            "projects": "ProjectsSection",
            "summary": "SummarySection",
            "contact": "ContactSection",
            "certificates": "CertificatesSection",
            "publications": "PublicationsSection",
            "languages": "LanguagesSection",
            "recommendations": "RecommendationsSection",
            "custom": "CustomSection",
            END: END,
        },
    )

    # Allow in-section follow-up routing or termination.
    for node, key in [
        ("SkillsSection", "skills"),
        ("ExperiencesSection", "experiences"),
        ("EducationSection", "education"),
        ("ProjectsSection", "projects"),
        ("SummarySection", "summary"),
        ("ContactSection", "contact"),
        ("CertificatesSection", "certificates"),
        ("PublicationsSection", "publications"),
        ("LanguagesSection", "languages"),
        ("RecommendationsSection", "recommendations"),
        ("CustomSection", "custom"),
    ]:
        graph.add_conditional_edges(
            node,
            route_to_section,
            {
                "skills": "SkillsSection",
                "experiences": "ExperiencesSection",
                "education": "EducationSection",
                "projects": "ProjectsSection",
                "summary": "SummarySection",
                "contact": "ContactSection",
                "certificates": "CertificatesSection",
                "publications": "PublicationsSection",
                "languages": "LanguagesSection",
                "recommendations": "RecommendationsSection",
                "custom": "CustomSection",
                "general_chat": "AnalyzeUserQuery",
                END: END,
            },
        )

    print("Compiling the graph...")
    compiled = graph.compile(checkpointer=checkpointer)
    print("Graph compiled successfully.")
    return compiled

# --- Interactive Terminal Chat Runner ---
async def run_interactive_session(compiled_graph: CompiledGraph[ResumeBuilderState]):
    """Interactive terminal loop for the compiled graph."""
    print("\nWelcome to the Resume Builder Chat!")
    print("Type 'quit' or 'exit' to end the session.")
    print("Ask about your JD, resume, or route to sections: skills, experiences, education, projects.")

    def last_assistant(messages: List[Message]) -> Message | None:
        for m in reversed(messages):
            if getattr(m, "role", None) == "assistant":
                return m
        return None

    def print_assistant(result: Dict[str, Any]):
        msgs = result.get("messages", []) if isinstance(result, dict) else []
        a = last_assistant(msgs)
        if not a:
            st = result.get("state") if isinstance(result, dict) else None
            if st is not None:
                ctx = getattr(st, "context", None)
                if ctx:
                    a = last_assistant(ctx)
        print(f"AI: {a.content}" if a else "AI: (No response)")

    def clone_state(old: ResumeBuilderState) -> ResumeBuilderState:
        """Create a fresh state object carrying forward key fields while resetting execution meta.

        We intentionally keep: jd_summary, resume_sections, section_objects, section_done, context.
        """
        new = ResumeBuilderState()
        new.jd_summary = old.jd_summary
        # Preserve any custom resume section raw data
        try:
            new.resume_sections = getattr(old, "resume_sections", None)
        except Exception:  # pragma: no cover
            pass
        new.section_objects = dict(old.section_objects)
        new.section_done = dict(old.section_done)
        new.context = list(old.context)
        return new

    # Seed: assistant greets first
    thread_id = str(uuid4())
    base_config = {"thread_id": thread_id, "recursion_limit": RECURSION_LIMIT}
    current_input: Dict[str, Any] = {"messages": [Message.from_text("SESSION_START", role="system")]}

    # First turn (auto)
    try:
        first = await compiled_graph.ainvoke(current_input, base_config, response_granularity="full")
        current_input["messages"] = first.get("messages", [])
        if (st := first.get("state")):
            current_input["state"] = clone_state(st)
        print_assistant(first)
    except Exception as e:  # pragma: no cover - startup robustness
        print(f"Startup error: {e}")

    # Chat loop
    while True:
        user_text = input("You: ")
        if user_text.lower() in {"quit", "exit"}:
            break

        current_input["messages"].append(Message.from_text(user_text, role="user"))
        print(f"all messages: {[m.content for m in current_input['messages']]}")

        # Trim messages
        if len(current_input["messages"]) > MAX_MESSAGES:
            current_input["messages"] = current_input["messages"][-MAX_MESSAGES:]
            print("(Trimmed chat history)")
            print(f"Current message count: {len(current_input['messages'])}")
            print(f"all messages: {[m.content for m in current_input['messages']]}")
        try:
            result = await compiled_graph.ainvoke(current_input, base_config, response_granularity="full")
            current_input["messages"] = result.get("messages", [])
            if (st := result.get("state")):
                current_input["state"] = clone_state(st)
            print_assistant(result)
        except Exception as e:
            print(f"Error: {e}")
            break

    print("\nChat session ended. Goodbye!")

