"""
resume_builder_state_and_router.py

Provides:
- ResumeBuilderState (extends AgentState; stores jd_summary, section_objects, current_section)
- async general_chat_and_section_routing node that uses the LLM to:
    * answer resume/JD queries using the given data, or
    * route to a section (by LLM decision) when the user asks or LLM infers routing is best,
    * if already in a section, immediately route to that section (no interference).
"""

import os
import json
import re
from typing import Any, Dict, Optional

# litellm (sync/async wrappers) - use completion or acompletion based on your runtime preference
from litellm import completion, acompletion


#local file imports
from agents.resume_builder_state import ResumeBuilderState

# -----------------------
# Helpers: LLM + parsing
# -----------------------
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini/gemini-2.5-flash-lite")
# Never hardcode API keys; expect user to export GOOGLE_API_KEY in environment.
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
OFFLINE_MODE = GOOGLE_API_KEY is None

def safe_extract_text(resp: Any) -> Optional[str]:
    """Extract the assistant text from common litellm ModelResponse shapes."""
    try:
        # Handle ModelResponse objects directly
        if hasattr(resp, "choices") and resp.choices:
            c0 = resp.choices[0]
            if hasattr(c0, "message") and c0.message:
                return getattr(c0.message, "content", None)
        # Handle streaming chunk-like objects or other common structures
        if hasattr(resp, "choices") and resp.choices:
            c0 = resp.choices[0]
            # Check for delta content first (common in streaming)
            if hasattr(c0, "delta") and c0.delta:
                return getattr(c0.delta, "content", None)
            # Fallback to message content if delta is not present
            if hasattr(c0, "message") and c0.message:
                return getattr(c0.message, "content", None)
        if hasattr(resp, "text") and resp.text:
            return resp.text
        # Handle dictionary responses
        if isinstance(resp, dict):
            if "choices" in resp and resp["choices"]:
                ch = resp["choices"][0]
                if isinstance(ch, dict):
                    if "message" in ch and isinstance(ch["message"], dict):
                        return ch["message"].get("content")
            if "candidates" in resp and resp["candidates"]:
                return resp["candidates"][0].get("content")
            if "content" in resp: # Direct content in dict
                return resp.get("content")
    except Exception as e:
        # Log the exception if any error occurs during extraction
        print(f"Warning: Error extracting text from response: {e}")
        pass
    # Return None if content cannot be extracted
    return None

def maybe_print_usage(resp: Any, label: str = ""):
    """Best-effort token usage printer for common shapes returned by litellm."""
    try:
        # 1) ModelResponse.usage
        if hasattr(resp, "usage") and resp.usage:
            u = resp.usage
            prompt = getattr(u, "prompt_tokens", getattr(u, "prompt_token_count", None))
            completion_t = getattr(u, "completion_tokens", getattr(u, "candidates_token_count", None))
            total = getattr(u, "total_tokens", getattr(u, "total_token_count", None))
            print(f"[Token Usage {label}] prompt={prompt} completion={completion_t} total={total}")
            return
        # 2) dict usage
        if isinstance(resp, dict) and "usage" in resp:
            u = resp["usage"]
            print(f"[Token Usage {label}] prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')} total={u.get('total_tokens')}")
    except Exception as e:
        # Log any errors during usage printing
        print(f"Warning: Error printing token usage: {e}")
        pass

async def call_llm_json_decision(system_prompt: str, user_payload: Dict[str, Any], max_tokens: int = 300) -> Dict[str, Any]:
    """
    Call the LLM (async) and expect JSON decision output.
    Prompt instructs the model to output valid JSON only.
    Returns parsed JSON dict or raises ValueError if not parseable.
    """
    # Build message: use a compact JSON payload to keep tokens small
    user_text = json.dumps(user_payload, separators=(",", ":"), ensure_ascii=False)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text}
    ]
    extra = {}
    if GOOGLE_API_KEY:
        extra["api_key"] = GOOGLE_API_KEY

    # Use async completion (acompletion) so this node can be async-compatible in the graph
    if OFFLINE_MODE:
        # Provide deterministic offline answer so app still works
        return {"action": "answer", "route": None, "answer": "(Offline) I received your query and will help once an API key is configured."}
    try:
        resp = await acompletion(model=LLM_MODEL, messages=messages, max_completion_tokens=max_tokens, **extra)
        maybe_print_usage(resp, "router")
        raw = safe_extract_text(resp) or ""
    except Exception as e:
        # Connectivity or auth issue -> degrade gracefully
        return {"action": "answer", "route": None, "answer": f"(LLM error) {e}. Please configure GOOGLE_API_KEY."}

    # attempt to extract the first JSON object in the response; if none, treat entire text as an answer
    m = re.search(r"(\{[\s\S]*\})", raw)
    if not m:
        return {"action": "answer", "route": None, "answer": raw.strip() or "(No content returned)"}
    jtxt = m.group(1)
    try:
        parsed = json.loads(jtxt)
        return parsed
    except json.JSONDecodeError:
        # Fallback to answer mode with raw text
        return {"action": "answer", "route": None, "answer": raw.strip() or "(Unparseable response)"}

# -----------------------
# Node: general_chat_and_section_routing
# -----------------------
async def general_chat_and_section_routing(state: ResumeBuilderState, config: Dict[str, Any]) -> Any:
    """
    Master node behavior (non-hardcoded):
      1. If state.current_section is set -> return {"route": current_section} immediately.
      2. Otherwise, send jd_summary + compact section_objects + user query to LLM with a tiny system prompt
         requesting JSON output indicating either:
            - action = "answer" (assistant should answer directly, don't route)
            - action = "route" (assistant suggests routing to <section>)
         Also return updated per-section metadata for each relevant section.
      3. Node updates state.section_objects and either appends assistant answer (action=answer)
         or returns {"route": "<section>"} (action=route).
    """
    # Detect if this is the first turn (no user message yet)
    last_msg = state.context[-1] if state.context else None
    first_turn = not state.context or (last_msg and getattr(last_msg, "role", "") != "user")
    user_text = ""
    if not first_turn:
        user_text = getattr(last_msg, "content", "") or ""
    else:
        # Seed a synthetic user query to drive initial LLM greeting
        user_text = "INITIAL_GREETING: Greet the user, summarize JD, list sections with alignment and missing requirements, invite next action."

    # 1. If already in-section, immediately route and let section node handle it (no LLM interference)
    if state.current_section:
        # Provide a JSON message indicating we should stay in the current section
        route_json = {"route": state.current_section}
        state.context.append(state.make_message("assistant", json.dumps(route_json)))
        return state
    
    if not state.jd_summary or not state.section_objects:
        # Populate dummy JD summary & sections for initial greeting
        state.jd_summary = (
            "JD Summary: Looking for a Python developer proficient in data analysis, APIs, cloud (AWS/GCP),"
            " and modern tooling (Docker, CI/CD). Bonus for NLP and vector database experience."
        )
        state.section_objects = {
            "skills": {"section_name": "skills", "alignment_score": 62, "missing_requirements": ["GCP", "Docker"], "recommended_question": "Do you have containerization experience?"},
            "experiences": {"section_name": "experiences", "alignment_score": 78, "missing_requirements": ["quantified impact"], "recommended_question": "Can you add metrics to achievements?"},
            "education": {"section_name": "education", "alignment_score": 90, "missing_requirements": [], "recommended_question": None},
            "projects": {"section_name": "projects", "alignment_score": 55, "missing_requirements": ["deployment details", "scaling"], "recommended_question": "Which project best shows scalability work?"},
        }


    # 2. Build compact payload for LLM: jd_summary + compact section_objects (only required fields)
    compact_sections = {}
    for s in state.resume_sections:
        so = state.section_objects.get(s, {})
        compact_sections[s] = {
            "section_name": s,
            "alignment_score": so.get("alignment_score"),
            "missing_requirements": so.get("missing_requirements", []),
            # "recommended_question": so.get("recommended_question")
        }

    payload = {
        # "jd_summary": (state.jd_summary or ""),
        "sections": compact_sections,
        "user_query": user_text
    }

    # 3. System prompt instructing strict JSON output
    system_prompt = (
        "You are a resume analysis assistant. Input provides: jd_summary, sections with alignment_score, missing_requirements, and a user_query."
        " Respond with STRICT JSON: {\"action\": (answer|route), \"route\": (section or null), \"answer\": (string or null), \"sections\": {optional updates}}."
        " If user_query starts with 'INITIAL_GREETING', ALWAYS set action='answer' and give a concise friendly greeting + key gaps + next-step suggestions."
        " Only choose action='route' when the user explicitly asks to work on a specific section or it's unambiguous."
        " Keep answer helpful and under 120 words. No markdown. JSON only."
    )

    # 4. Call LLM for decision
    try:
        parsed = await call_llm_json_decision(system_prompt, payload, max_tokens=500)
    except Exception as e:
        if state.current_section:
            # Already in a section; do not add extra message to avoid loops
            return state
        fallback_system = "You are a concise resume assistant. Answer the user using the JD and sections provided."
        fallback_msg = f"JD: {state.jd_summary}\nSections: {json.dumps(compact_sections)}\nUser query: {user_text}"
        # call synchronous completion (or acompletion) for simple textual reply
        try:
            extra = {}
            if GOOGLE_API_KEY:
                extra["api_key"] = GOOGLE_API_KEY
            resp = completion(model=LLM_MODEL, messages=[{"role":"system","content":fallback_system},{"role":"user","content":fallback_msg}], max_completion_tokens=200, **extra)
            maybe_print_usage(resp, "fallback_answer")
            text = safe_extract_text(resp) or "Sorry — I couldn't generate a response."
        except Exception as fallback_e:
            # Log the error during fallback call
            print(f"Error during fallback LLM call: {fallback_e}")
            text = "Sorry — analysis temporarily unavailable. Try again later."
        state.context.append(state.make_message("assistant", text))
        return state

    # 5. Validate parsed JSON and act
    action = parsed.get("action")
    route_to = parsed.get("route")
    answer_text = parsed.get("answer")
    sec_updates = parsed.get("sections") or parsed.get("section_updates") or {}

    # Update state.section_objects with any returned updates
    for sec_name, sec_info in sec_updates.items():
        if sec_name not in state.resume_sections:
            continue
        existing = state.section_objects.get(sec_name, {})
        # merge known fields defensively
        existing["section_name"] = sec_name
        if "alignment_score" in sec_info:
            existing["alignment_score"] = sec_info["alignment_score"]
        if "missing_requirements" in sec_info:
            existing["missing_requirements"] = sec_info["missing_requirements"]
        if "recommended_question" in sec_info:
            existing["recommended_question"] = sec_info["recommended_question"]
        if "notes" in sec_info:
            existing["notes"] = sec_info["notes"]
        state.section_objects[sec_name] = existing

    # 6. If action == "route", validate route_to is a known section and return routing dict
    if action == "route" and route_to and route_to in state.resume_sections:
        state.current_section = route_to
        confirm_json = {"route": route_to, "note": parsed.get("reason") or f"Routing to '{route_to}'"}
        state.context.append(state.make_message("assistant", json.dumps(confirm_json)))
        return state

    # 7. If action == "answer", append answer_text
    if action == "answer":
        if not answer_text:
            answer_text = "I cannot determine an answer — please provide more details or ask to route to a specific section."
        state.context.append(state.make_message("assistant", answer_text))
        return state

    # 8. Unknown action — fallback safe reply
    fallback = "I couldn't decide automatically. Would you like me to (1) analyze sections to suggest improvements, or (2) open a specific section? Use /skills, /experiences, /education, or /projects."
    state.context.append(state.make_message("assistant", fallback))
    return state
