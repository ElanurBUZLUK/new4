from src.tools import select_card_meanings


def test_meaning_selection_basic():
    cards = [
        {
            "position_index": 0,
            "card_id": "major_00_fool",
            "reversed": False,
        }
    ]
    spread = {
        "roles": [{"position_index": 0, "role": "situation"}]
    }
    question_frame = {"domain": "love"}

    result = select_card_meanings.invoke(
        {
            "cards": cards,
            "spread": spread,
            "question_frame": question_frame,
        }
    )

    assert isinstance(result, dict)
    assert "cards" in result
    assert len(result["cards"]) == 1
    enriched = result["cards"][0]

    assert enriched["meaning"]["domain"] == "love"
    primary = enriched["meaning"]["primary"].lower()
    assert any(token in primary for token in ["ask", "aşk", "ilis", "iliş"])
    assert enriched["meaning"]["source"] in {"kb_domain", "kb_universal"}


def test_meaning_fallback_unknown_card():
    cards = [{"position_index": 0, "card_id": "unknown", "reversed": False}]
    spread = {"roles": [{"position_index": 0, "role": "focus"}]}
    question_frame = {"domain": "general"}

    result = select_card_meanings.invoke(
        {
            "cards": cards,
            "spread": spread,
            "question_frame": question_frame,
        }
    )

    enriched = result["cards"][0]
    assert enriched["meaning"]["source"] == "fallback"
    assert result["meta"]["fallback_cards"] == 1


def test_meaning_role_context():
    cards = [{"position_index": 0, "card_id": "major_00_fool", "reversed": False}]
    spread = {"roles": [{"position_index": 0, "role": "action"}]}
    question_frame = {"domain": "career"}

    result = select_card_meanings.invoke(
        {
            "cards": cards,
            "spread": spread,
            "question_frame": question_frame,
        }
    )

    enriched = result["cards"][0]
    assert isinstance(enriched["meaning"]["role_context"], str)
