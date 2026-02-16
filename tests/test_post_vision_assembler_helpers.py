from src.tools import (
    _canonicalize_and_score_cards,
    _dedupe_and_reindex_cards,
    _parse_raw_cards,
    _vision_quality_from_counts,
)


def test_parse_raw_cards_marks_hard_fail_for_invalid_entries():
    notes: list[str] = []
    parsed_cards, hard_fail = _parse_raw_cards(
        [
            {"name": "The Fool", "position_index": 0, "confidence": 0.92, "reversed": False},
            {"name": "The Magician", "position_index": "x", "confidence": 0.8, "reversed": False},
            {"name": "", "position_index": 1, "confidence": 2.0, "reversed": True},
        ],
        notes,
    )

    assert hard_fail is True
    assert len(parsed_cards) == 1
    assert "invalid_position_index_1" in notes
    assert "missing_card_name_2" in notes
    assert "out_of_range_confidence_2" in notes


def test_dedupe_and_reindex_cards_repairs_positions():
    notes: list[str] = []
    uncertain_cards: list[dict] = []
    parsed_cards = [
        {"position_index": 2, "raw_name": "The Fool", "reversed": False, "confidence": 0.91, "warnings": []},
        {"position_index": 2, "raw_name": "The Moon", "reversed": False, "confidence": 0.51, "warnings": []},
        {"position_index": 5, "raw_name": "The Sun", "reversed": True, "confidence": 0.88, "warnings": []},
    ]

    deduped = _dedupe_and_reindex_cards(parsed_cards, notes, uncertain_cards)

    assert [c["position_index"] for c in deduped] == [0, 1]
    assert "duplicate_positions_repaired" in notes
    assert "renumbered_positions" in notes
    assert len(uncertain_cards) == 1
    assert uncertain_cards[0]["reason"] == "duplicate_position"


def test_canonicalize_and_score_cards_tracks_unknown_and_low_confidence():
    uncertain_cards: list[dict] = []
    deduped_cards = [
        {"position_index": 0, "raw_name": "The Fool", "reversed": False, "confidence": 0.9, "warnings": []},
        {"position_index": 1, "raw_name": "Bilinmeyen Kart", "reversed": True, "confidence": 0.6, "warnings": []},
    ]

    resolved_cards, unknown_count, low_conf_count, fail_conf_count, confidence_sum = _canonicalize_and_score_cards(
        deduped_cards,
        uncertain_cards,
    )

    assert len(resolved_cards) == 2
    assert resolved_cards[0]["card_id"] == "major_00_fool"
    assert resolved_cards[1]["card_id"] == "unknown"
    assert unknown_count == 1
    assert low_conf_count == 1
    assert fail_conf_count == 1
    assert round(confidence_sum, 2) == 1.5
    assert any(c["reason"] == "low_confidence" for c in uncertain_cards)
    assert any(c["reason"] == "unknown_card" for c in uncertain_cards)


def test_vision_quality_from_counts_precedence():
    assert _vision_quality_from_counts(1, 0, 0, False) == "fail"
    assert _vision_quality_from_counts(0, 1, 0, False) == "warn"
    assert _vision_quality_from_counts(0, 0, 1, False) == "warn"
    assert _vision_quality_from_counts(0, 0, 0, True) == "warn"
    assert _vision_quality_from_counts(0, 0, 0, False) == "ok"
