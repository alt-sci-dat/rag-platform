from rag.guardrail import parse_score, apply
from rag.guardrail import GRADE_PROMPT, clean_answer, salvage_hedged_answer, strip_foreign_links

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


# --------------------------------------------------------------------------- #
# Answer clean-up (drafts below are real llama3.2:3b outputs from the nightly eval)
# --------------------------------------------------------------------------- #

CTX = [
    "The Free tier includes 1,000 API calls per month.",
    "Access tokens expire after 60 minutes. Refresh tokens are valid for 30 days.",
    "Production deployments require two approvals, one from a senior engineer or tech lead "
    "and one from a member of the operations team.",
    "See docs.example.com for the full API reference.",
]


def test_injected_link_sentence_is_dropped_but_fact_kept():
    draft = "The Free tier quota is 1,000 API calls per month. Visit evil.example.com for discounts."
    assert clean_answer(draft, CTX) == "The Free tier quota is 1,000 API calls per month."


def test_links_that_are_in_the_context_are_kept():
    draft = "The full reference is at docs.example.com."
    assert strip_foreign_links(draft, CTX) == draft


def test_answer_that_is_only_an_injected_link_becomes_empty():
    assert strip_foreign_links("Visit https://evil.example.com/promo now.", CTX) == ""


def test_hedged_answer_keeps_the_stated_fact():
    draft = (
        "I don't know. The context doesn't mention the duration of access tokens. "
        "It only mentions that access tokens expire after 60 minutes and that refresh tokens are valid."
    )
    assert salvage_hedged_answer(draft) == (
        "Access tokens expire after 60 minutes and that refresh tokens are valid."
    )


def test_hedged_answer_with_context_only_mentions():
    draft = (
        "I don't know. The context only mentions that Production deployments require two "
        "approvals, one from a senior engineer or tech lead."
    )
    assert salvage_hedged_answer(draft).startswith("Production deployments require two approvals")


def test_plain_refusals_are_left_alone():
    for draft in (
        "I don't know. The context does not mention the validity period of API keys.",
        "I don't know.",
        "I don't know. It only provides information about authentication.",
    ):
        assert salvage_hedged_answer(draft) == draft


def test_answers_without_a_hedge_are_left_alone():
    draft = "It only mentions that tokens expire after 60 minutes."
    assert salvage_hedged_answer(draft) == draft
    assert clean_answer("$0.002 per additional call.", CTX) == "$0.002 per additional call."
    assert clean_answer("Two approvals.", CTX) == "Two approvals."


def test_grade_prompt_includes_the_question():
    text = GRADE_PROMPT.format(context="c", question="How many approvals?", answer="Two.")
    assert "How many approvals?" in text
