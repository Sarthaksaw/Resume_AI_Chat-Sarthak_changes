# src/graph_builder.py

import logging
from typing import Any, Dict, List, Optional, Callable
import json
import os
import re
from uuid import uuid4

from pyagenity.graph import (
    StateGraph,
    CompiledGraph,
    Node,
    ToolNode,
    Edge,
)
from pyagenity.state import AgentState
from pyagenity.utils import (
    Message,
    END,
    START,
    CallbackManager,
    DependencyContainer,
    ResponseGranularity,
)
from pyagenity.checkpointer import InMemoryCheckpointer
from pyagenity.publisher import ConsolePublisher # Example publisher

# Import your custom state and agent nodes
from agents.resume_builder_state import ResumeBuilderState
from agents.general_chat_section_routing import general_chat_and_section_routing

# Import other agent nodes as needed (e.g., for specific sections)
async def skills_section_node(state: ResumeBuilderState, config: Dict[str, Any]) -> ResumeBuilderState:
    """Placeholder for the skills section node."""
    print("\n--- Entering Skills Section ---")
    # If the user's query is not a routing command, process it as a chat
    if state.current_section and state.current_section == "skills":
        # Here you would typically call an LLM or other logic to process the user's query
        # within the context of the 'skills' section.
        # For this skeleton, we'll just acknowledge the section and wait for further input.
        if state.context and state.context[-1].role == "user":
            state.context.append(state.make_message("assistant", "You are in the skills section. How can I help you with your skills?"))
        else:
            state.context.append(state.make_message("assistant", "Welcome to the skills section. Please tell me about your skills."))
    else:
        # This case should ideally not be reached if routing is handled correctly,
        # but as a fallback, we'll reset current_section and return to general chat.
        state.current_section = None
        state.context.append(state.make_message("assistant", "Returning to general chat. What would you like to do?"))

    # state.current_section = None
    return state

async def experiences_section_node(state: ResumeBuilderState, config: Dict[str, Any]) -> ResumeBuilderState:
    """Placeholder for the experiences section node."""
    print("\n--- Entering Experiences Section ---")
    if state.current_section and state.current_section == "experiences":
        if state.context and state.context[-1].role == "user":
            state.context.append(state.make_message("assistant", "You are in the experiences section. Tell me about your work experiences."))
        else:
            state.context.append(state.make_message("assistant", "Welcome to the experiences section. Please describe your work experiences."))
    else:
        state.current_section = None
        state.context.append(state.make_message("assistant", "Returning to general chat. What would you like to do?"))
    # state.current_section = None
    return state

async def education_section_node(state: ResumeBuilderState, config: Dict[str, Any]) -> ResumeBuilderState:
    """Placeholder for the education section node."""
    print("\n--- Entering Education Section ---")
    if state.current_section and state.current_section == "education":
        if state.context and state.context[-1].role == "user":
            state.context.append(state.make_message("assistant", "You are in the education section. What is your educational background?"))
        else:
            state.context.append(state.make_message("assistant", "Welcome to the education section. Please tell me about your education."))
    else:
        state.current_section = None
        state.context.append(state.make_message("assistant", "Returning to general chat. What would you like to do?"))
    # state.current_section = None
    return state

async def projects_section_node(state: ResumeBuilderState, config: Dict[str, Any]) -> ResumeBuilderState:
    """Placeholder for the projects section node."""
    print("\n--- Entering Projects Section ---")
    if state.current_section and state.current_section == "projects":
        if state.context and state.context[-1].role == "user":
            state.context.append(state.make_message("assistant", "You are in the projects section. Tell me about your projects."))
        else:
            state.context.append(state.make_message("assistant", "Welcome to the projects section. Please describe your projects."))
    else:
        state.current_section = None
        state.context.append(state.make_message("assistant", "Returning to general chat. What would you like to do?"))
    # state.current_section = None
    return state


def build_resume_graph(
    checkpointer: InMemoryCheckpointer[ResumeBuilderState] | None = None,
    publisher: ConsolePublisher | None = None,
    dependency_container: DependencyContainer | None = None,
    callback_manager: CallbackManager | None = None,
) -> CompiledGraph[ResumeBuilderState]:
    """
    Builds and compiles the PyAgenity StateGraph for the resume builder.
    Includes routing logic for different sections.
    """
    print("Building the resume builder graph...")

    # Initialize components if not provided
    checkpointer = checkpointer or InMemoryCheckpointer[ResumeBuilderState]()
    publisher = publisher or ConsolePublisher()
    dependency_container = dependency_container or DependencyContainer()
    callback_manager = callback_manager or CallbackManager()

    # Initialize the graph with your custom state type
    # Use ResumeBuilderState() for the initial state
    graph = StateGraph[ResumeBuilderState](
        state=ResumeBuilderState(),
        publisher=publisher,
        dependency_container=dependency_container,
    )

    # --- Add Nodes ---
    # The main routing node
    graph.add_node("AnalyzeUserQuery", general_chat_and_section_routing)

    # Nodes for each section (placeholders for now)
    graph.add_node("SkillsSection", skills_section_node)
    graph.add_node("ExperiencesSection", experiences_section_node)
    graph.add_node("EducationSection", education_section_node)
    graph.add_node("ProjectsSection", projects_section_node)

    # --- Define Edges ---
    # Initial flow: Start by analyzing the user query
    graph.set_entry_point("AnalyzeUserQuery")

    # Define the routing logic based on the output of AnalyzeUserQuery
    # The AnalyzeUserQuery node returns a dictionary like {"route": "section_name"} or {"answer": "response"}
    def route_to_section(state: ResumeBuilderState, **kwargs) -> str:
        """Route purely based on current_section."""
        if state.current_section in {"skills", "experiences", "education", "projects"}:
            print(f"Routing to section: {state.current_section}")
            return state.current_section
        return END

    # Add conditional edges from AnalyzeUserQuery
    # The condition function will inspect the state to determine the next node
    graph.add_conditional_edges(
        "AnalyzeUserQuery",
        route_to_section,
        # Map possible routes to node names. END signifies the graph should terminate.
        # The keys here ("skills", "experiences", etc.) must match the 'route' values from the LLM.
        {"skills": "SkillsSection", "experiences": "ExperiencesSection", "education": "EducationSection", "projects": "ProjectsSection", END: END}
    )

    # Add edges from section nodes back to AnalyzeUserQuery to allow further interaction
    # or to END if the section is completed.
    graph.add_edge("SkillsSection", END)
    graph.add_edge("ExperiencesSection", END)
    graph.add_edge("EducationSection", END)
    graph.add_edge("ProjectsSection", END)

    # Add edges from section nodes to END if they are meant to be terminal for that path
    # For now, we loop back to AnalyzeUserQuery to allow further interaction.
    # graph.add_edge("SkillsSection", END)

    # --- Compile the graph ---
    print("Compiling the graph...")
    compiled_graph = graph.compile(checkpointer=checkpointer)
    print("Graph compiled successfully.")

    return compiled_graph

# --- Interactive Terminal Chat Runner ---
async def run_interactive_session(compiled_graph: CompiledGraph[ResumeBuilderState]):
    """
    Runs an interactive chat session with the compiled PyAgenity graph.
    """
    print("\nWelcome to the Resume Builder Chat!")
    print("Type 'quit' or 'exit' to end the session.")
    print("You can ask questions about your JD or resume sections.")
    print("You can also try to route to sections like 'skills', 'experiences', etc.")

    # Helper: extract last assistant message from a list
    def _last_assistant(msgs: List[Message]) -> Message | None:
        for m in reversed(msgs):
            if getattr(m, "role", None) == "assistant":
                return m
        return None

    # Helper: print assistant message from invocation result
    def _print_from_result(result: Dict[str, Any]) -> None:
        msgs = result.get("messages", []) if isinstance(result, dict) else []
        assistant = _last_assistant(msgs)
        if not assistant and isinstance(result, dict):
            st = result.get("state")
            if st is not None:
                ctx = getattr(st, "context", None) or (st.get("context") if isinstance(st, dict) else None)
                if ctx:
                    assistant = _last_assistant(ctx)
        if assistant:
            print(f"AI: {assistant.content}")
        else:
            print("AI: (No response generated)")

    # NOTE: Previously we reseeded state each turn which could confuse the graph's
    # internal step tracking and contribute to recursion limit triggers. We now retain
    # the existing state and only manipulate the message list (light trimming) to keep
    # context size manageable without resetting the execution metadata.

    # Seed with a system message so first turn triggers greeting logic (no user yet)
    initial_input: Dict[str, Any] = {"messages": [Message.from_text("SESSION_START", role="system")]}
    config = {"thread_id": str(uuid4()), "recursion_limit": 50}

    # First automatic invocation (assistant greets)
    try:
        first_result = await compiled_graph.ainvoke(initial_input, config, response_granularity="full")
        initial_input["messages"] = first_result.get("messages", [])
        # Preserve the evolving state (step counter will continue, so recursion_limit must be high enough)
        if (new_state := first_result.get("state")):
            initial_input["state"] = new_state
        _print_from_result(first_result)
    except Exception as e:
        print(f"Startup error: {e}")

    # Interactive loop
    while True:
        user_input = input("You: ")
        if user_input.lower() in {"quit", "exit"}:
            break

        initial_input["messages"].append(Message.from_text(user_input, role="user"))
        try:
            turn_result = await compiled_graph.ainvoke(initial_input, config, response_granularity="full")
            initial_input["messages"] = turn_result.get("messages", [])
            # Keep existing state; just clear any stale current_section after a section turn
            if (st := turn_result.get("state")) and getattr(st, "current_section", None) not in {None, ""}:
                # If we routed to a section node it would have ended already; reset for next general turn
                try:
                    st.current_section = None
                except Exception:
                    pass

            # Trim messages to avoid unbounded growth (keep last 24 messages including new turn)
            if len(initial_input["messages"]) > 24:
                initial_input["messages"] = initial_input["messages"][-24:]
            _print_from_result(turn_result)
        except Exception as e:
            print(f"An error occurred: {e}")
            break

    print("\nChat session ended. Goodbye!")

