import json
from datetime import date
from pathlib import Path

from src.tools import MAJOR_ARCANA, MINOR_COURT_RANKS, MINOR_NUMBER_RANKS, MINOR_SUIT_DEFS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KB_DIR = PROJECT_ROOT / "data" / "tarot_kb"
KB_DIR.mkdir(parents=True, exist_ok=True)


def generate_template() -> None:
    kb = {
        "_schema_version": "v1",
        "_last_updated": date.today().isoformat(),
        "_notes": "Fill in meanings manually or use LLM-assisted completion",
    }

    for idx, name, slug, _tr_aliases in MAJOR_ARCANA:
        card_id = f"major_{idx:02d}_{slug}"
        kb[card_id] = {
            "upright": {
                "universal": f"[TODO: {name} upright universal meaning]",
                "domains": {
                    "love": f"[TODO: {name} upright in love]",
                    "career": f"[TODO: {name} upright in career]",
                    "finance": f"[TODO: {name} upright in finance]",
                    "general": f"[TODO: {name} upright general]",
                },
                "roles": {
                    "past": "",
                    "present": "",
                    "future": "",
                    "action": "",
                },
                "themes": [],
                "timing_hint": "",
            },
            "reversed": {
                "universal": f"[TODO: {name} reversed]",
                "domains": {},
                "roles": {},
                "themes": [],
            },
        }

    for suit in MINOR_SUIT_DEFS:
        for number, rank, _aliases in MINOR_NUMBER_RANKS:
            card_id = f"{suit}_{number:02d}"
            kb[card_id] = {
                "upright": {
                    "universal": f"[TODO: {rank} of {suit} upright]",
                    "domains": {},
                    "roles": {},
                    "themes": [],
                },
                "reversed": {
                    "universal": f"[TODO: {rank} of {suit} reversed]",
                    "domains": {},
                    "themes": [],
                },
            }

        for rank_code, rank, _aliases in MINOR_COURT_RANKS:
            card_id = f"{suit}_{rank_code}"
            kb[card_id] = {
                "upright": {
                    "universal": f"[TODO: {rank} of {suit} upright]",
                    "domains": {},
                    "roles": {},
                    "themes": [],
                },
                "reversed": {
                    "universal": f"[TODO: {rank} of {suit} reversed]",
                    "domains": {},
                    "themes": [],
                },
            }

    output_path = KB_DIR / "meanings_template.json"
    output_path.write_text(json.dumps(kb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Template generated: {output_path}")


if __name__ == "__main__":
    generate_template()
