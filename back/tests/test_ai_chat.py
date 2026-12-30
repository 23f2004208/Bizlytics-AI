"""Ask Bizlytics: answers come from the computed evidence, with or without a language model."""

from __future__ import annotations

import json

import pytest

from app.api.deps import get_ai_provider
from app.services import ai_chat_service, ai_prompts
from app.services.ai_provider import AIProviderError
from tests.conftest import register
from tests.datasets import bakery_sheet
from tests.ml_data import retail_sheet
from tests.test_ai_insights import FakeProvider, load

BAKERY = bakery_sheet()
RETAIL = retail_sheet()


@pytest.fixture
def owner(client):
    return register(client)


@pytest.fixture
def retail(client, owner, shared_sheets) -> int:
    source_id = load(client, shared_sheets, "1RetailSheet0001-shared", RETAIL)
    assert client.post("/api/ai/insights", json={}).json()["status"] == "COMPLETED"
    return source_id


@pytest.fixture
def bakery(client, owner, shared_sheets) -> int:
    source_id = load(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, "day_first")
    assert client.post("/api/ai/insights", json={}).json()["status"] == "COMPLETED"
    return source_id


def ask(client, question: str, **extra) -> dict:
    response = client.post("/api/ai/ask", json={"question": question, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def cited(body: dict) -> list[str]:
    return [item["id"] for item in body["evidence"]]


@pytest.fixture
def use_model(app):
    def install(reply) -> FakeProvider:
        provider = FakeProvider(reply)
        app.dependency_overrides[get_ai_provider] = lambda: provider
        return provider

    return install


class TestWithoutALanguageModel:
    """AI_PROVIDER=none: the question is matched to analyses and answered with their facts as they stand."""

    def test_the_example_questions_from_the_specification(self, client, retail):
        decrease = ask(client, "Why did sales decrease?")
        assert cited(decrease) == ["sales.growth", "sales.trend", "product.decline"]
        # The premise is wrong for this dataset, and the answer says so before anything else.
        assert decrease["answer"].startswith(
            "The analytics show what changed, not why it changed. The latest comparison shows an increase in sales, "
            "not a decrease. Revenue in the last 30 days"
        )

        growing = ask(client, "What products are growing?")
        assert cited(growing) == ["product.gain", "product.rising.1"]
        assert "grew the most" in growing["answer"] and "statistically significant upward trend" in growing["answer"]

        forecast = ask(client, "What does the forecast indicate?")
        assert cited(forecast) == ["forecast.total", "forecast.range", "forecast.accuracy"]
        assert forecast["answer"].startswith("The forecast for the next 7 days")

        together = ask(client, "Which products are commonly purchased together?")
        assert cited(together) == ["basket.summary", "basket.rule.1", "basket.rule.2"]
        assert "it does not show that buying one causes buying the other" in together["answer"]

        investigate = ask(client, "What should I investigate?")
        assert cited(investigate)[:2] == ["anomaly.summary", "anomaly.1"] and "product.decline" in cited(investigate)
        assert "On 7 March 2026, sales were" in investigate["answer"]

    def test_every_answer_carries_its_evidence_and_says_how_it_was_produced(self, client, retail):
        body = ask(client, "How are sales doing?")
        assert (body["answered_by"], body["insufficient"], body["notes"]) == ("rules", False, [])
        assert body["language_model"] == {"configured": False, "provider": None, "model": None}
        assert body["question"] == "How are sales doing?" and body["generated_at"]
        assert body["dataset"]["data_source_id"] == retail
        assert all(item["statement"] in body["answer"] and item["source"] for item in body["evidence"])
        assert body["answer"] == " ".join(item["statement"] for item in body["evidence"])  # nothing added

    @pytest.mark.parametrize(
        ("question", "expected"),
        [
            ("Which products sell best?", ["product.top.1", "product.top.2", "product.top.3", "product.concentration"]),
            ("Which products are declining?", ["product.decline"]),
            ("Tell me about my customer segments", ["customer.overview", "segment.1", "segment.2", "segment.quality"]),
            ("Which category brings in the most?", ["category.1", "category.2", "category.3"]),
            ("Which category sells best?", ["category.1", "category.2", "category.3"]),  # "sells best" is not about products here
            ("Is my data quality good?", ["quality.summary"]),
            ("What is expected next week?", ["forecast.total", "forecast.range", "forecast.accuracy"]),
            ("Were there any unusual days?", ["anomaly.summary", "anomaly.1", "anomaly.2", "product.decline", "quality.summary"]),
        ],
    )
    def test_questions_are_routed_to_the_analysis_they_are_about(self, client, retail, question, expected):
        assert cited(ask(client, question)) == expected

    def test_a_question_the_analytics_cannot_answer_says_so(self, client, retail):
        body = ask(client, "What will the weather be like tomorrow?")
        assert (body["evidence"], body["insufficient"], body["answered_by"]) == ([], True, "rules")
        assert body["answer"] == ai_chat_service.NO_MATCH

    def test_a_why_question_is_told_that_the_data_shows_what_not_why(self, client, bakery):
        body = ask(client, "Why did sales decrease?")
        assert body["answer"].startswith("The analytics show what changed, not why it changed. Revenue in the last 7 days")
        assert "5% lower" in body["answer"] and "not a decrease" not in body["answer"]  # here they really did fall

    def test_missing_customer_data_is_stated_not_invented(self, client, bakery):
        body = ask(client, "Who are my loyal customers and what do they prefer?")
        assert body["answer"] == "Customer segmentation is unavailable for this dataset. Customer ID was not detected."
        assert (cited(body), body["insufficient"]) == (["customers.unavailable"], True)

    def test_answers_come_from_stored_evidence_without_recomputing(self, client, retail, monkeypatch):
        from app.services import ai_evidence_service, forecasting_service

        monkeypatch.setattr(forecasting_service, "run", lambda *a, **k: pytest.fail("a model was retrained"))
        monkeypatch.setattr(ai_evidence_service, "build_evidence", lambda *a, **k: pytest.fail("evidence was rebuilt"))
        assert ask(client, "What does the forecast indicate?")["evidence"]

    def test_asking_before_the_insights_exist_is_a_clear_conflict(self, client, owner, shared_sheets):
        load(client, shared_sheets, "1BakerySheet0001-shared", BAKERY, "day_first")
        response = client.post("/api/ai/ask", json={"question": "How are sales?"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "INSIGHTS_NOT_READY"

    def test_no_dataset_yet(self, client, owner):
        response = client.post("/api/ai/ask", json={"question": "How are sales?"})
        assert response.status_code == 404 and response.json()["error"]["code"] == "NO_DATASET"

    @pytest.mark.parametrize(
        "payload",
        [{}, {"question": ""}, {"question": "  a "}, {"question": "x" * 501}, {"question": "How are sales?", "history": []},
         {"question": ["How are sales?"]}, {"question": "How are sales?", "data_source_id": "all"}],
    )  # fmt: skip
    def test_invalid_questions_are_rejected(self, client, retail, payload):
        response = client.post("/api/ai/ask", json=payload)
        assert response.status_code == 422 and response.json()["error"]["code"] == "VALIDATION_ERROR"


class TestWithALanguageModel:
    def test_the_model_is_given_the_rules_the_evidence_and_the_question_as_data(self, client, retail, use_model, db):
        provider = use_model(lambda payload: {"answer": "Bread is the #1 product by revenue.", "evidence_ids": ["product.top.1"],
                                              "insufficient": False})  # fmt: skip
        ask(client, "Which product sells best?")
        system, user, schema = provider.calls[0]
        assert system == ai_prompts.ASK_SYSTEM and schema == ai_prompts.ASK_SCHEMA
        payload = json.loads(user)
        assert set(payload) == {"dataset", "evidence", "question"} and payload["question"] == "Which product sells best?"
        assert all(set(item) == {"id", "statement"} for item in payload["evidence"])
        assert "Which product sells best?" not in system  # the question is data, never part of the instructions
        assert not any(row[1] in user or row[6] in user for row in RETAIL[1:20])  # no transaction or customer id

    def test_a_grounded_answer_is_returned_with_the_facts_it_cites(self, client, retail, use_model):
        use_model(lambda payload: {
            "answer": "Bread is the #1 product by revenue with 996.00, which is 26.1% of total revenue.",
            "evidence_ids": ["product.top.1"], "insufficient": False,
        })  # fmt: skip
        body = ask(client, "Which product sells best?")
        assert body["answered_by"] == "model" and body["notes"] == []
        assert body["answer"] == "Bread is the #1 product by revenue with 996.00, which is 26.1% of total revenue."
        assert cited(body) == ["product.top.1"] and body["evidence"][0]["source"] == "Product analytics"

    @pytest.mark.parametrize(
        ("reply", "why"),
        [
            ({"answer": "Bread brought in 2,500.00 last month.", "evidence_ids": ["product.top.1"]}, "an invented number"),
            ({"answer": "Coffee is the #1 product by revenue.", "evidence_ids": ["product.top.1"]}, "a product its citation does not mention"),
            ({"answer": "Croissants are your best seller.", "evidence_ids": ["product.top.1"]}, "a product that does not exist"),
            ({"answer": "Bread is the #1 product by revenue.", "evidence_ids": ["product.best"]}, "a citation that does not exist"),
            ({"answer": "Bread is the #1 product by revenue.", "evidence_ids": []}, "no citation at all"),
            ({"answer": "Bread will stay the best seller next year.", "evidence_ids": ["product.top.1"]}, "a promise"),
            ({"answer": "Bread sells best because of its price.", "evidence_ids": ["product.top.1"]}, "a causal claim"),
            ({"answer": "", "evidence_ids": ["product.top.1"]}, "an empty answer"),
            ({"evidence_ids": ["product.top.1"]}, "no answer"),
            ("Bread sells best.", "prose instead of JSON"),
            (AIProviderError("server_error", "500 out of memory"), "a provider error"),
        ],
    )
    def test_an_answer_that_fails_the_evidence_check_is_replaced_by_the_facts_themselves(self, client, retail, use_model, reply, why):
        use_model(lambda payload: reply if not isinstance(reply, dict) else {"insufficient": False, **reply})
        response = client.post("/api/ai/ask", json={"question": "Which product sells best?"})
        body = response.json()
        assert body["answered_by"] == "rules", why
        assert cited(body) == ["product.top.1", "product.top.2", "product.top.3", "product.concentration"]
        assert body["answer"].startswith("Bread is the #1 product by revenue with 996.00")
        assert len(body["notes"]) == 1 and "quotes the computed analytics directly instead" in body["notes"][0]
        for leaked in ("2,500.00", "Croissants", "next year", "its price", "out of memory"):
            assert leaked not in response.text

    def test_a_model_that_cites_everything_has_verified_nothing(self, client, retail, use_model):
        """Seen with a real small model: it cited all 21 facts, which made every figure in the dataset "its evidence"."""
        answer = "Bread is the #1 product by revenue with 996.00."
        use_model(lambda payload: {"answer": answer, "evidence_ids": [item["id"] for item in payload["evidence"]],
                                   "insufficient": False})  # fmt: skip
        body = ask(client, "Which product sells best?")
        assert body["answered_by"] == "rules" and len(body["notes"]) == 1
        assert cited(body) == ["product.top.1", "product.top.2", "product.top.3", "product.concentration"]

        # The same answer resting on a handful of facts is accepted, and shows only those facts.
        few = ["product.top.1", "product.top.2", "product.top.3", "product.concentration", "sales.total", "sales.growth"]
        assert len(few) == ai_chat_service.MAX_FACTS_IN_ANSWER
        use_model(lambda payload: {"answer": answer, "evidence_ids": few, "insufficient": False})
        body = ask(client, "Which product sells best?")
        assert (body["answered_by"], cited(body)) == ("model", few)
        use_model(lambda payload: {"answer": answer, "evidence_ids": [*few, "sales.trend"], "insufficient": False})
        assert ask(client, "Which product sells best?")["answered_by"] == "rules"

    @pytest.mark.parametrize("fragment", ["Coffee", "Bread, Coffee", "insufficient", "Bread sells best.", "Bread, Coffee, and Butter"])
    def test_a_fragment_is_not_an_answer(self, client, retail, use_model, fragment):
        """Seen with real small models: a bare product name (the wrong one), or a list of names, as the answer."""
        use_model(lambda payload: {"answer": fragment, "evidence_ids": ["product.top.1", "product.top.2"], "insufficient": False})
        body = ask(client, "Which product sells the most?")
        assert body["answered_by"] == "rules" and body["answer"].startswith("Bread is the #1 product by revenue with 996.00")

    @pytest.mark.parametrize(
        "answer",
        [
            "Coffee is the top-selling product.",  # it is #2
            "Coffee sells the most, ahead of Bread.",
            "Bread is the #1 product by revenue with 837.00.",  # Coffee's figure
            "Coffee is the #2 product with 26.1% of total revenue.",  # Bread's share
        ],
    )
    def test_real_names_and_figures_combined_wrongly_are_rejected(self, client, retail, use_model, answer):
        use_model(lambda payload: {"answer": answer, "evidence_ids": ["product.top.1", "product.top.2"], "insufficient": False})
        body = ask(client, "Which product sells the most?")
        assert body["answered_by"] == "rules", answer
        assert body["answer"].startswith("Bread is the #1 product by revenue with 996.00 (26.1% of total revenue). Coffee is the #2")
        # The same facts, combined correctly, are accepted.
        right = "Bread is the top-selling product with 996.00, ahead of Coffee with 837.00."
        use_model(lambda payload: {"answer": right, "evidence_ids": ["product.top.1", "product.top.2"], "insufficient": False})
        assert ask(client, "Which product sells the most?")["answer"] == right

    def test_a_why_question_is_always_told_that_the_data_does_not_show_the_cause(self, client, retail, use_model):
        described = "Revenue in the last 30 days was 1,362.50, which is 14.3% higher than the 30 days before."
        use_model(lambda payload: {"answer": described, "evidence_ids": ["sales.growth"], "insufficient": False})
        body = ask(client, "Why did my sales change?")
        assert body["answered_by"] == "model"
        assert body["answer"] == f"{ai_chat_service.NO_CAUSE} {described}"
        # Not for a question that does not ask for a reason, and not twice when the model says it itself.
        assert ask(client, "How did my sales change?")["answer"] == described
        honest = f"{described} The evidence does not show why sales changed."
        use_model(lambda payload: {"answer": honest, "evidence_ids": ["sales.growth"], "insufficient": False})
        assert ask(client, "Why did my sales change?")["answer"] == honest

    def test_the_model_may_say_the_evidence_is_insufficient(self, client, retail, use_model):
        use_model(lambda payload: {
            "answer": "The evidence does not include weather, so this cannot be answered.", "evidence_ids": [], "insufficient": True,
        })  # fmt: skip
        body = ask(client, "Will the weather affect sales?")
        assert (body["answered_by"], body["insufficient"], body["evidence"]) == ("model", True, [])

    def test_the_specifications_example_of_missing_customer_data(self, client, bakery, use_model):
        """Incorrect: "Your loyal customers prefer…". Correct: say that it cannot be assessed."""
        use_model(lambda payload: {"answer": "Your loyal customers prefer Rye Bread and Croissant.",
                                   "evidence_ids": ["customers.unavailable"], "insufficient": False})  # fmt: skip
        wrong = ask(client, "What do my loyal customers prefer?")
        assert wrong["answered_by"] == "rules"
        assert wrong["answer"] == "Customer segmentation is unavailable for this dataset. Customer ID was not detected."

        correct = "Customer-level behaviour cannot be assessed because customer identifiers are unavailable."
        use_model(lambda payload: {"answer": correct, "evidence_ids": ["customers.unavailable"], "insufficient": True})
        right = ask(client, "What do my loyal customers prefer?")
        assert (right["answered_by"], right["answer"], right["insufficient"]) == ("model", correct, True)

    def test_a_number_in_the_question_is_not_evidence(self, client, retail, use_model):
        use_model(lambda payload: {"answer": "Yes, sales grew 80% last month.", "evidence_ids": ["sales.growth"], "insufficient": False})
        body = ask(client, "Did sales grow 80% last month?")
        assert body["answered_by"] == "rules" and "14.3% higher" in body["answer"] and "80%" not in body["answer"]

    def test_the_question_may_name_something_the_evidence_lacks(self, client, retail, use_model):
        use_model(lambda payload: {"answer": "There is no product called Bagels in the evidence.", "evidence_ids": [], "insufficient": True})
        body = ask(client, "How are Bagels selling?")
        assert body["answered_by"] == "model" and body["answer"] == "There is no product called Bagels in the evidence."

    def test_each_question_stands_alone(self, client, retail, use_model):
        provider = use_model(lambda payload: {"answer": "Bread is the #1 product by revenue.", "evidence_ids": ["product.top.1"],
                                              "insufficient": False})  # fmt: skip
        ask(client, "Which product sells best?")
        ask(client, "And the second?")
        assert len(provider.calls) == 2
        assert "Which product sells best?" not in provider.calls[1][1]  # no history is sent or kept


class TestTenantIsolation:
    def test_answers_only_ever_use_the_callers_own_evidence(self, client, retail, make_client, shared_sheets):
        bob = make_client()
        register(bob, email="bob@example.com", business_name="Bob's Bakery")
        load(bob, shared_sheets, "1BobBakery000001-shared", BAKERY, "day_first")
        assert bob.post("/api/ai/insights", json={}).json()["status"] == "COMPLETED"

        foreign = bob.post("/api/ai/ask", json={"question": "Which products sell best?", "data_source_id": retail})
        assert foreign.status_code == 404
        body = ask(bob, "Which products sell best?")
        assert "Rye Bread" in body["answer"] and "Coffee" not in body["answer"] and "996.00" not in body["answer"]
        assert "Rye Bread" not in ask(client, "Which products sell best?")["answer"]
