from rag.guardrail import parse_score, apply

NOT_CONFIDENT = "I'm not confident enough to answer this from the documents."


def test_parse_score_from_messy_text():
    assert parse_score("Groundedness: 0.85 because ...") == 0.85
    assert parse_score("0.4") == 0.4
    assert parse_score("no number here") == 0.0


def test_parse_score_bare_decimal_and_bounds():
    # LLMs commonly drop the leading zero; must not read ".85" as 0.0
    assert parse_score("score: .85") == 0.85
    assert parse_score("1.0") == 1.0
    assert parse_score("**0.6**") == 0.6
    assert parse_score("0") == 0.0
    assert parse_score("1") == 1.0


def test_apply_below_threshold_overrides():
    confident, override = apply(0.5, 0.7)
    assert confident is False
    assert override == NOT_CONFIDENT


def test_apply_at_or_above_threshold_passes():
    confident, override = apply(0.8, 0.7)
    assert confident is True
    assert override is None


def test_parse_score_ignores_numbers_before_the_score():
    # Reasoning before the score must not be read as the score (fails open otherwise).
    reply = "1. The answer says refunds take 30 days; the context does not say this.\nScore: 0.1"
    assert parse_score(reply) == 0.1
    assert parse_score("Claim 1 is unsupported, claim 2 is unsupported. Overall: 0.2") == 0.2
    assert parse_score("On a scale from 0 to 1, I'd rate it 0.3") == 0.3
    assert parse_score("1) unsupported\n2) unsupported\n0.0") == 0.0


def test_parse_score_scales_and_out_of_range_fail_closed():
    assert parse_score("Score: 8/10") == 0.8
    assert parse_score("9 / 10") == 0.9
    assert parse_score("Score: 7") == 0.0  # no scale given: ambiguous, so not confident
    assert parse_score("Groundedness: 1.0 (all claims supported)") == 1.0
    assert parse_score("The answer is fully supported. 1") == 1.0
