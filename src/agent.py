from __future__ import annotations

import json
from copy import deepcopy
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .tools import (
    apply_safety_filters,
    assemble_post_vision_reading,
    classify_tarot_question,
    select_card_meanings,
)

load_dotenv()


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    payload: dict[str, Any]
    question_classification: dict[str, Any]
    assembled: dict[str, Any]
    meaning_selection: dict[str, Any]
    safety_result: dict[str, Any]
    output: dict[str, Any]
    error: str


PRIMARY_TO_DOMAIN = {
    "para_finans": "finance",
    "kariyer_is": "career",
    "ask_iliskiler": "love",
    "aile_ev": "family",
    "saglik_iyiolus": "health",
    "egitim": "education",
    "hukuk_resmi": "legal",
    "sosyal_cevre": "social",
    "ruhsal_gelisim": "spiritual",
}


def _find_latest_human_content(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            content = msg.content
            if isinstance(content, str):
                return content
            return json.dumps(content, ensure_ascii=False)
    return ""


def _normalize_router_input(
    router_input: dict[str, Any],
    question_classification: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    normalized = deepcopy(router_input)
    notes: list[str] = []

    existing_domain = str(normalized.get("domain") or "").strip().lower()
    primary = str(question_classification.get("primary") or "").strip()
    inferred_domain = PRIMARY_TO_DOMAIN.get(primary)

    if inferred_domain and existing_domain in {"", "general", "unknown"}:
        normalized["domain"] = inferred_domain
        notes.append("router_domain_inferred_from_classification")

    return normalized, notes


def parse_input(state: AgentState) -> AgentState:
    raw = _find_latest_human_content(state.get("messages", []))
    if not raw:
        return {"error": "No human message found in state."}

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {"error": f"Invalid JSON payload: {exc.msg}"}

    if not isinstance(payload, dict):
        return {"error": "Payload must be a JSON object."}
    if "vision_input" not in payload or "router_input" not in payload:
        return {"error": "Payload must include 'vision_input' and 'router_input'."}
    return {"payload": payload}


def classify_question_node(state: AgentState) -> AgentState:
    payload = state.get("payload", {})
    router_input = payload.get("router_input")
    if not isinstance(router_input, dict):
        return {"question_classification": {}}

    question_text = str(router_input.get("question_text") or "").strip()
    if not question_text:
        return {"question_classification": {}}

    try:
        classification = classify_tarot_question.invoke({"question": question_text})
    except Exception as exc:  # pragma: no cover - defensive fallback
        classification = {"primary": "ruhsal_gelisim", "confidence": 0.0, "error": str(exc)}
    return {"question_classification": classification}


def assemble_node(state: AgentState) -> AgentState:
    payload = deepcopy(state.get("payload", {}))
    router_input = payload.get("router_input")
    if not isinstance(router_input, dict):
        router_input = {}

    question_classification = state.get("question_classification", {})
    normalized_router, normalization_notes = _normalize_router_input(router_input, question_classification)
    payload["router_input"] = normalized_router

    assembled = assemble_post_vision_reading.invoke(
        {
            "vision_input": payload.get("vision_input"),
            "router_input": payload.get("router_input"),
            "user_preferences": payload.get("user_preferences"),
        }
    )

    if not isinstance(assembled, dict):
        return {"error": "Assembler returned non-JSON output."}

    assembled_meta = assembled.setdefault("meta", {})
    if isinstance(assembled_meta, dict):
        if question_classification:
            assembled_meta["question_classification"] = question_classification
        notes = assembled_meta.get("notes")
        if isinstance(notes, list):
            assembled_meta["notes"] = sorted(set(notes + normalization_notes))
        elif normalization_notes:
            assembled_meta["notes"] = sorted(set(normalization_notes))

    return {"assembled": assembled}


def select_meanings_node(state: AgentState) -> AgentState:
    assembled = deepcopy(state.get("assembled", {}))
    if not isinstance(assembled, dict):
        return {"error": "Assembled payload missing for meaning selection."}

    cards = assembled.get("cards")
    if not isinstance(cards, list):
        cards = []

    result = select_card_meanings.invoke(
        {
            "cards": cards,
            "spread": assembled.get("spread", {}),
            "question_frame": assembled.get("question_frame", {}),
        }
    )
    if not isinstance(result, dict):
        return {"error": "Meaning selector returned non-JSON output."}

    enriched_cards = result.get("cards")
    if not isinstance(enriched_cards, list):
        return {"error": "Meaning selector returned invalid cards payload."}

    assembled["cards_enriched"] = enriched_cards
    assembled_meta = assembled.setdefault("meta", {})
    if isinstance(assembled_meta, dict):
        meaning_meta = result.get("meta") if isinstance(result.get("meta"), dict) else {}
        assembled_meta["meaning_selection"] = meaning_meta

        meaning_notes = meaning_meta.get("notes") if isinstance(meaning_meta.get("notes"), list) else []
        notes = assembled_meta.get("notes")
        if isinstance(notes, list):
            assembled_meta["notes"] = sorted(set(notes + [str(n) for n in meaning_notes]))
        elif meaning_notes:
            assembled_meta["notes"] = sorted(set([str(n) for n in meaning_notes]))

    return {"assembled": assembled, "meaning_selection": result}


def apply_safety_node(state: AgentState) -> AgentState:
    assembled = deepcopy(state.get("assembled", {}))
    if not isinstance(assembled, dict):
        return {"error": "Assembled payload missing for safety filtering."}

    enriched_cards = assembled.get("cards_enriched")
    if not isinstance(enriched_cards, list):
        enriched_cards = assembled.get("cards") if isinstance(assembled.get("cards"), list) else []

    result = apply_safety_filters.invoke(
        {
            "enriched_cards": enriched_cards,
            "question_frame": assembled.get("question_frame", {}),
            "narrative": None,
        }
    )
    if not isinstance(result, dict):
        return {"error": "Safety filter returned non-JSON output."}

    safety_meta = result.get("safety_meta") if isinstance(result.get("safety_meta"), dict) else {}
    assembled["safety"] = safety_meta

    assembled_meta = assembled.setdefault("meta", {})
    if isinstance(assembled_meta, dict):
        assembled_meta["safety"] = safety_meta

    return {"assembled": assembled, "safety_result": result}


def build_clarification_output_node(state: AgentState) -> AgentState:
    assembled = deepcopy(state.get("assembled", {}))
    meta = assembled.setdefault("meta", {})
    if isinstance(meta, dict):
        meta["workflow"] = {
            "status": "needs_clarification",
            "next_step": "ask_user_clarification",
        }
    return {"output": assembled}


def build_final_output_node(state: AgentState) -> AgentState:
    assembled = deepcopy(state.get("assembled", {}))
    meta = assembled.setdefault("meta", {})
    if isinstance(meta, dict):
        meta["workflow"] = {
            "status": "ready",
            "next_step": "downstream_interpretation",
        }
    return {"output": assembled}


def build_error_output_node(state: AgentState) -> AgentState:
    return {
        "output": {
            "status": "error",
            "error": str(state.get("error") or "Unknown pipeline error."),
        }
    }


def emit_output_node(state: AgentState) -> AgentState:
    output = state.get("output", {})
    text = json.dumps(output, ensure_ascii=False)
    return {"messages": [AIMessage(content=text)]}


def _route_after_parse(state: AgentState) -> str:
    return "error" if state.get("error") else "classify"


def _route_after_assemble(state: AgentState) -> str:
    if state.get("error"):
        return "error"

    assembled = state.get("assembled", {})
    if not isinstance(assembled, dict):
        return "error"

    question_frame_cl = bool(
        assembled.get("question_frame", {}).get("clarification", {}).get("needed", False)
    )
    quality_cl = bool(assembled.get("quality", {}).get("clarification_needed", False))
    return "clarify" if (question_frame_cl or quality_cl) else "final"


def build_graph(_extra_tools: list | None = None):
    # _extra_tools intentionally unused in deterministic pipeline mode.
    g = StateGraph(AgentState)
    g.add_node("parse_input", parse_input)
    g.add_node("classify_question", classify_question_node)
    g.add_node("assemble", assemble_node)
    g.add_node("select_meanings", select_meanings_node)
    g.add_node("apply_safety", apply_safety_node)
    g.add_node("clarification_output", build_clarification_output_node)
    g.add_node("final_output", build_final_output_node)
    g.add_node("error_output", build_error_output_node)
    g.add_node("emit_output", emit_output_node)

    g.add_edge(START, "parse_input")
    g.add_conditional_edges(
        "parse_input",
        _route_after_parse,
        {
            "classify": "classify_question",
            "error": "error_output",
        },
    )
    g.add_edge("classify_question", "assemble")
    g.add_edge("assemble", "select_meanings")
    g.add_edge("select_meanings", "apply_safety")
    g.add_conditional_edges(
        "apply_safety",
        _route_after_assemble,
        {
            "clarify": "clarification_output",
            "final": "final_output",
            "error": "error_output",
        },
    )
    g.add_edge("clarification_output", "emit_output")
    g.add_edge("final_output", "emit_output")
    g.add_edge("error_output", "emit_output")
    g.add_edge("emit_output", END)

    return g.compile()
