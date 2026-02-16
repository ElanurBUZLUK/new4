import json

from langchain_core.messages import HumanMessage

from src.agent import build_graph


def test_full_pipeline_no_clarification():
    payload = {
        "vision_input": {
            "language": "tr",
            "cards": [
                {"position_index": 0, "name": "The Fool", "confidence": 0.95, "reversed": False},
                {"position_index": 1, "name": "Ace of Cups", "confidence": 0.88, "reversed": False},
                {"position_index": 2, "name": "Knight of Swords", "confidence": 0.91, "reversed": True},
            ],
            "spread_hint": "past_present_future",
        },
        "router_input": {
            "question_text": "Yeni tanistigim kisiyle iliski gelisir mi?",
            "domain": "love",
            "sub_intent": "outcome",
            "time_horizon": "near_future",
            "sensitivity_flags": [],
        },
        "user_preferences": {
            "app_mode": "standard",
        },
    }

    graph = build_graph()
    result = graph.invoke({"messages": [HumanMessage(content=json.dumps(payload, ensure_ascii=False))]})

    output_text = result["messages"][-1].content
    output = json.loads(output_text)

    assert output["meta"]["workflow"]["status"] == "ready"
    assert "cards_enriched" in output
    assert len(output["cards_enriched"]) == 3

    for card in output["cards_enriched"]:
        assert "meaning" in card
        assert "primary" in card["meaning"]
        assert card["meaning"]["domain"] == "love"


def test_clarification_triggered():
    payload = {
        "vision_input": {
            "cards": [
                {"position_index": 0, "name": "belirsiz", "confidence": 0.45, "reversed": False}
            ]
        },
        "router_input": {
            "question_text": "Ne olur?",
            "domain": "general",
        },
    }

    graph = build_graph()
    result = graph.invoke({"messages": [HumanMessage(content=json.dumps(payload, ensure_ascii=False))]})

    output = json.loads(result["messages"][-1].content)

    assert output["meta"]["workflow"]["status"] == "needs_clarification"
    assert output["quality"]["clarification_needed"] or output["question_frame"]["clarification"]["needed"]
