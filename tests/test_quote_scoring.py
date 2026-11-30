"""The quote-scoring contract on small independent inputs."""

import copy
import json
from typing import cast

import pytest

from drawing_reader import quote_scoring as quoting
from drawing_reader.characters import Box


def reference() -> quoting.Reference:
    return {
        "document": {"drawing": "EXAMPLE 12", "revision": "A", "sha256": "a" * 64},
        "page_boxes": [(0.0, 0.0, 100.0, 100.0)],
        "requirements": [
            {
                "id": "part-number",
                "claim": {
                    "kind": "title block",
                    "field": "PART NUMBER",
                    "text": "EXAMPLE 12",
                    "unit": None,
                    "scope": "printed",
                    "qualifiers": {},
                },
                "other_spellings": [],
                "critical": True,
                "evidence": {
                    "value": {
                        "page": 1,
                        "printed": "EXAMPLE 12",
                        "required": (10.0, 10.0, 30.0, 15.0),
                        "allowed": (9.0, 9.0, 31.0, 16.0),
                    }
                },
            }
        ],
    }


def review(key: quoting.Reference) -> quoting.Review:
    return {
        "document": {**key["document"]},
        "pages": [{"page": 1, "status": "complete"}],
        "proposals": [
            {
                **key["requirements"][0]["claim"],
                "evidence": {"value": {"page": 1, "box": (10.0, 10.0, 30.0, 15.0)}},
            }
        ],
    }


def test_the_plain_json_contract_preserves_a_match() -> None:
    key = reference()
    proposal = cast(quoting.Review, json.loads(json.dumps(review(key))))
    actual = quoting.score(cast(quoting.Reference, json.loads(json.dumps(key))), proposal)
    assert actual["matched"] == 1 and actual["complete"]


def test_a_bounded_crop_may_include_space_around_the_print() -> None:
    key = reference()
    result = review(key)
    result["proposals"][0]["evidence"]["value"]["box"] = (9.5, 9.5, 30.5, 15.5)
    assert quoting.score(key, result)["complete"]


def test_two_references_for_the_same_evidence_make_a_proposal_ambiguous() -> None:
    key = reference()
    another = copy.deepcopy(key["requirements"][0])
    another["id"] = "another-field-at-the-same-place"
    key["requirements"].append(another)
    actual = quoting.score(key, review(key))
    assert not actual["complete"]
    assert actual["matched"] == 0
    assert actual["rejected"] == [{"proposal_index": 0, "reason": "ambiguous evidence"}]
    assert actual["critical_missing"] == ["part-number", "another-field-at-the-same-place"]


def test_duplicate_proposals_leave_only_one_match() -> None:
    key = reference()
    result = review(key)
    result["proposals"].append(copy.deepcopy(result["proposals"][0]))
    actual = quoting.score(key, result)
    assert actual["matched"] == 1
    assert actual["missing"] == []
    assert not actual["complete"]
    assert actual["rejected"] == [{"proposal_index": 1, "reason": "duplicate proposal"}]


def test_duplicate_page_statuses_are_rejected() -> None:
    key = reference()
    result = review(key)
    result["pages"].append({"page": 1, "status": "refused"})
    with pytest.raises(ValueError, match="unique pages"):
        quoting.score(key, result)


@pytest.mark.parametrize("page", [True, 1.0])
def test_evidence_pages_must_be_integers(page: object) -> None:
    key = reference()
    result = review(key)
    result["proposals"][0]["evidence"]["value"]["page"] = cast(int, page)
    actual = quoting.score(key, result)
    assert actual["matched"] == 0
    assert actual["rejected"] == [{"proposal_index": 0, "reason": "unavailable source page"}]


def test_an_empty_answer_key_cannot_establish_completeness() -> None:
    key = reference()
    result = review(key)
    key["requirements"].clear()
    result["proposals"].clear()
    with pytest.raises(ValueError, match="at least one keyed requirement"):
        quoting.score(key, result)


@pytest.mark.parametrize("box", [(9.0, 9.0, 101.0, 16.0), (9.0, 9.0, float("inf"), 16.0)])
def test_a_reference_window_must_stay_in_the_page(box: Box) -> None:
    key = reference()
    key["requirements"][0]["evidence"]["value"]["allowed"] = box
    with pytest.raises(ValueError, match="Invalid evidence region"):
        quoting.score(key, review(key))


def test_a_duplicate_reference_identifier_fails_validation() -> None:
    key = reference()
    key["requirements"].append(copy.deepcopy(key["requirements"][0]))
    with pytest.raises(ValueError, match="unique and nonempty"):
        quoting.score(key, review(key))


def test_a_noncritical_omission_is_distinct_from_a_critical_one() -> None:
    key = reference()
    result = review(key)
    result["proposals"].clear()
    key["requirements"][0]["critical"] = False
    actual = quoting.score(key, result)
    assert actual["missing"] == ["part-number"]
    assert actual["critical_missing"] == []
    assert not actual["complete"]
