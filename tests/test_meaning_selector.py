from src.tools import select_card_meanings


def test_select_card_meanings_uses_domain_and_role_context():
    result = select_card_meanings.invoke(
        {
            "cards": [
                {
                    "position_index": 2,
                    "card_id": "major_00_fool",
                    "display_name": "The Fool",
                    "reversed": False,
                }
            ],
            "spread": {
                "roles": [
                    {"position_index": 0, "role": "past"},
                    {"position_index": 1, "role": "present"},
                    {"position_index": 2, "role": "future"},
                ]
            },
            "question_frame": {"domain": "love"},
        }
    )

    cards = result["cards"]
    assert len(cards) == 1
    meaning = cards[0]["meaning"]
    assert meaning["source"] == "kb_domain"
    assert "iliski" in meaning["primary"].lower()
    assert "yakinda" in meaning["role_context"].lower()


def test_select_card_meanings_fallback_for_unknown_card():
    result = select_card_meanings.invoke(
        {
            "cards": [
                {
                    "position_index": 0,
                    "card_id": "unknown",
                    "display_name": "Unknown",
                    "reversed": True,
                }
            ],
            "spread": {"roles": [{"position_index": 0, "role": "focus"}]},
            "question_frame": {"domain": "general"},
        }
    )

    cards = result["cards"]
    assert len(cards) == 1
    assert cards[0]["meaning"]["source"] == "fallback"
    assert result["meta"]["fallback_cards"] == 1
    assert "unknown" in result["meta"]["missing_card_ids"]
