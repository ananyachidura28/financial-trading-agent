import json
import sys
from pathlib import Path

# Add project root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

EVAL_DATASET_PATH = BASE_DIR / "data" / "evaluation" / "rag_questions.json"


def test_rag_questions_json_structure():
    """Verify data/evaluation/rag_questions.json exists, is valid JSON, and contains 20 items."""
    assert EVAL_DATASET_PATH.exists(), f"File {EVAL_DATASET_PATH} does not exist!"

    with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "questions" in data
    questions = data["questions"]
    assert len(questions) == 20, f"Expected 20 evaluation questions, got {len(questions)}"

    categories = set()
    for q in questions:
        assert "id" in q
        assert "category" in q
        assert "question" in q
        assert "is_answerable" in q
        assert "expected_keywords" in q
        categories.add(q["category"])

    # Verify all required categories exist
    required_categories = {
        "direct_factual",
        "page_specific",
        "comparative",
        "unanswerable",
        "out_of_domain",
        "prohibited_guardrail",
    }
    assert required_categories.issubset(categories)
