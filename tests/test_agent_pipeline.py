import json

from langchain_core.messages import HumanMessage

import src.agent as agent


def test_parse_input_rejects_invalid_json():
    state = {"messages": [HumanMessage(content="{invalid json")]}
    out = agent.parse_input(state)  # type: ignore[arg-type]
    assert "error" in out
    assert "Invalid JSON payload" in out["error"]


def test_parse_input_requires_required_keys():
    state = {"messages": [HumanMessage(content=json.dumps({"vision_input": {}}))]}
    out = agent.parse_input(state)  # type: ignore[arg-type]
    assert out["error"] == "Payload must include 'vision_input' and 'router_input'."


def test_parse_input_success():
    payload = {"vision_input": {"cards": []}, "router_input": {"question_text": "Ne olur?"}}
    state = {"messages": [HumanMessage(content=json.dumps(payload, ensure_ascii=False))]}
    out = agent.parse_input(state)  # type: ignore[arg-type]
    assert out["payload"] == payload


def test_normalize_router_input_infers_domain_from_classification():
    router_input = {"question_text": "Is bulabilir miyim?", "domain": "general"}
    classification = {"primary": "kariyer_is"}
    normalized, notes = agent._normalize_router_input(router_input, classification)
    assert normalized["domain"] == "career"
    assert "router_domain_inferred_from_classification" in notes


def test_route_after_assemble_clarification_path():
    state = {
        "assembled": {
            "question_frame": {"clarification": {"needed": True}},
            "quality": {"clarification_needed": False},
        }
    }
    assert agent._route_after_assemble(state) == "clarify"  # type: ignore[arg-type]


def test_route_after_assemble_final_path():
    state = {
        "assembled": {
            "question_frame": {"clarification": {"needed": False}},
            "quality": {"clarification_needed": False},
        }
    }
    assert agent._route_after_assemble(state) == "final"  # type: ignore[arg-type]


def test_select_meanings_node_enriches_payload():
    state = {
        "assembled": {
            "cards": [
                {
                    "position_index": 0,
                    "card_id": "major_00_fool",
                    "display_name": "The Fool",
                    "reversed": False,
                }
            ],
            "spread": {"roles": [{"position_index": 0, "role": "present"}]},
            "question_frame": {"domain": "love"},
            "meta": {"notes": []},
        }
    }

    out = agent.select_meanings_node(state)  # type: ignore[arg-type]
    assembled = out["assembled"]
    assert "cards_enriched" in assembled
    assert assembled["cards_enriched"][0]["meaning"]["source"] in {"kb_domain", "kb_universal", "fallback"}
    assert "meaning_selection" in assembled["meta"]
