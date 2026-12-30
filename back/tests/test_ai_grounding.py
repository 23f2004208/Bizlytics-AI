"""Hallucination safeguards: what model-written text may and may not say about its evidence."""

from __future__ import annotations

from datetime import date

import pytest

from app.services.ai_grounding import build_scope, extract_dates, extract_numbers, violations


def fact(fact_id, topic, statement, *, entities=(), available=True, source="Dashboard analytics", values=None, extreme=None,
         conditional=()):  # fmt: skip
    return {"id": fact_id, "topic": topic, "statement": statement, "entities": list(entities), "available": available,
            "source": source, "values": values or {}, "extreme": extreme, "conditional": list(conditional)}  # fmt: skip


GROWTH = fact(
    "sales.growth", "sales",
    "Revenue in the last 30 days (6 March 2026 to 4 April 2026) was INR 12,345.50, 14.2% higher than the 30 days "
    "before (INR 10,810.40).",
)  # fmt: skip
ANOMALY = fact(
    "anomaly.1", "anomalies",
    "On 7 March 2026, sales were INR 241.50 against an expected INR 52.00: a high-severity spike. Sales were 364% "
    "higher than expected for a Saturday.",
    source="Anomaly detection (Isolation Forest)",
)  # fmt: skip
BREAD = fact("product.top.1", "products", "Bread is the #1 product by revenue with INR 996.00 (26.1% of total revenue).",
             entities=["Bread"], source="Product analytics", extreme="top")  # fmt: skip
TEA = fact("product.decline", "products", "Tea fell the most: INR 48.00 in the last 30 days against INR 60.00 before (20% lower).",
           entities=["Tea"], source="Product analytics", extreme="decline")  # fmt: skip
BUTTER = fact("product.top.2", "products", "Butter is the #2 product by revenue with INR 812.00 (21.3% of total revenue).",
              entities=["Butter"], source="Product analytics")  # fmt: skip
CONCENTRATION = fact("product.concentration", "products",
                     "The top 3 products together account for 66.5% of revenue; the dataset has 7 products.",
                     source="Product analytics")  # fmt: skip
RULE = fact(
    "basket.rule.1", "basket",
    "31.6% of transactions (130 of 411) contain Bread together with Butter. When a transaction includes Bread, it also "
    "includes Butter 79% of the time, 2.5 times as often as Butter appears in transactions overall. This shows the "
    "products are bought together; it does not show that buying one causes buying the other.",
    entities=["Bread", "Butter"], source="Market basket analysis (Apriori)", conditional=[79],
)  # fmt: skip
NO_CUSTOMERS = fact("customers.unavailable", "customers",
                    "Customer segmentation is unavailable for this dataset. Customer ID was not detected.", available=False)  # fmt: skip
SEGMENT = fact("segment.1", "customers", "High-value customers: 14 customers (29.2% of customers) who account for 65.2% of customer revenue.",
               entities=["High-value customers"], source="Customer segmentation (K-Means)")  # fmt: skip
ALL = [GROWTH, ANOMALY, BREAD, TEA, RULE, NO_CUSTOMERS, SEGMENT]


def check(text: str, *cited, **options) -> list[str]:
    return violations(text, build_scope(list(cited), ALL, **options))


def assert_rejected(text: str, *cited, because: str, **options) -> None:
    problems = check(text, *cited, **options)
    assert any(because in problem for problem in problems), problems


class TestNumbers:
    def test_figures_copied_from_the_evidence_pass(self):
        assert check("Revenue was INR 12,345.50 in the last 30 days, 14.2% higher than the INR 10,810.40 before.", GROWTH) == []

    @pytest.mark.parametrize(
        "text",
        [
            "Revenue rose about 14%.",  # 14.2% rounded to a whole percent
            "Revenue reached INR 12,346.",  # rounded to a whole unit
            "Revenue reached INR 12.3k.",  # rounded to a tenth of a thousand
            "Revenue reached 12.35 thousand.",
            "Revenue was 0.142 higher as a share.",  # the same figure written as a ratio
            "Revenue was 14.2 percent higher.",
        ],
    )
    def test_a_correct_rounding_of_an_evidence_figure_passes(self, text):
        assert check(text, GROWTH) == []

    @pytest.mark.parametrize(
        ("text", "wrong"),
        [
            ("Revenue rose 41.2%.", "41.2%"),  # digits swapped
            ("Revenue rose 15%.", "15%"),  # not a rounding of 14.2
            ("Revenue reached INR 12,000.", "12,000"),  # "about" is not rounding
            ("Revenue reached INR 13k.", "13k"),
            ("Revenue rose 14.2% over 4 weeks.", "4"),  # the evidence says 30 days
            ("Revenue was INR 1,534.90 higher.", "1,534.90"),  # a difference the model computed itself
            ("Revenue is expected to reach INR 15,000 next month.", "15,000"),
        ],
    )
    def test_a_figure_that_is_not_in_the_evidence_is_rejected(self, text, wrong):
        assert_rejected(text, GROWTH, because=f"number not in the evidence: {wrong}")

    def test_number_words_are_figures_too(self):
        assert_rejected("Sales rose over the last four weeks.", GROWTH, because="number not in the evidence: four")
        assert_rejected("Sales doubled.", GROWTH, because="number not in the evidence: doubled")
        assert check("Bread and Butter appear together 2.5 times as often.", RULE) == []
        assert_rejected("Bread makes up thirty percent of revenue.", BREAD, because="number not in the evidence: thirty")

    def test_figures_may_only_come_from_the_facts_that_are_cited(self):
        """Tea's numbers cannot be attached to an insight about Bread."""
        assert check("Bread brought in INR 996.00.", BREAD) == []
        assert_rejected("Bread brought in INR 48.00.", BREAD, because="number not in the evidence: 48.00")

    def test_a_digit_inside_a_product_name_is_not_a_figure(self):
        seven_up = fact("product.top.2", "products", "7 Up is the #2 product by revenue with INR 500.00.", entities=["7 Up"])
        assert check("7 Up is the #2 product with INR 500.00.", seven_up) == []
        assert_rejected("7 Up sold 7 times as much.", seven_up, because="number not in the evidence: 7")

    def test_a_product_name_cannot_vouch_for_a_number(self):
        """Prompt injection through the sheet: a name that contains a claim does not make the claim true."""
        planted = fact("product.top.3", "products", "Sales rose 500% is the #3 product by revenue with INR 10.00.",
                       entities=["Sales rose 500%"])  # fmt: skip
        assert_rejected("Good news: revenue grew 500% this month.", planted, because="number not in the evidence: 500%")

    def test_list_markers_are_layout_not_figures(self):
        assert check("1. Revenue rose 14.2%.\n2. It reached INR 12,345.50.", GROWTH) == []

    def test_extraction_reads_separators_scales_and_percent_signs(self):
        found = {(round(n.value, 6), n.percent) for n in extract_numbers("1,23,456.50 and 12.3k and 5 million and 79% and 3 percent")}
        assert found == {(123456.5, False), (12300.0, False), (5_000_000.0, False), (79.0, True), (3.0, True)}
        assert [n.value for n in extract_numbers("A5 paper, v2.1 and item-3")] == [3.0]  # only the free-standing 3


class TestDates:
    def test_dates_are_read_in_the_usual_written_forms(self):
        dates, weekdays, _ = extract_dates("On 7 March 2026, March 7th, the 7th of March, 2026-03-07 and in March 2026 (a Saturday).")
        # (day, month, year); 0 where the text did not say.
        assert sorted((d.day or 0, d.month, d.year or 0) for d in dates) == [
            (0, 3, 2026), (7, 3, 0), (7, 3, 0), (7, 3, 2026), (7, 3, 2026)
        ]  # fmt: skip
        assert weekdays == ["Saturday"]

    def test_a_date_at_the_end_of_a_sentence_is_still_a_date(self):
        scope = build_scope([fact("x", "customers", "Customers last bought 12 days before 4 April 2026.")], ALL)
        assert date(2026, 4, 4) in scope.dates
        assert violations("The median customer last bought 12 days before 4 April 2026.", scope) == []

    @pytest.mark.parametrize("text", ["Sales spiked on 7 March 2026.", "Sales spiked on March 7.", "Sales spiked on the 7th of March.",
                                      "Sales spiked on 2026-03-07.", "Sales spiked in March.", "Sales spiked on a Saturday in 2026."])  # fmt: skip
    def test_a_date_from_the_evidence_passes_however_it_is_written(self, text):
        assert check(text, ANOMALY) == []

    @pytest.mark.parametrize(
        ("text", "because"),
        [
            ("Sales spiked on 17 August 2026.", "date not in the evidence: 17 August 2026"),
            ("Sales spiked on 8 March 2026.", "date not in the evidence: 8 March 2026"),
            ("Sales spiked on 7 March 2025.", "date not in the evidence: 7 March 2025"),
            ("Sales spiked in April.", "date not in the evidence: April"),
            ("Sales spiked on a Sunday.", "weekday not in the evidence: Sunday"),
            ("Sales spiked in 2025.", "number not in the evidence: 2025"),
        ],
    )
    def test_a_date_that_is_not_in_the_evidence_is_rejected(self, text, because):
        assert_rejected(text, ANOMALY, because=because)

    def test_the_verb_may_is_not_the_month(self):
        assert check("You may want to look at the Saturday spike.", ANOMALY) == []


class TestNames:
    def test_names_from_the_cited_facts_pass(self):
        assert check("Bread and Butter are bought together in 31.6% of transactions.", RULE) == []

    def test_an_invented_product_is_rejected(self):
        assert_rejected("Customers also like Bagels with Bread.", RULE, because="name not in the evidence: Bagels")
        assert_rejected("The owner of Olivia's Bakery should bundle them.", RULE, because="name not in the evidence: Olivia's")

    def test_a_real_product_that_is_not_in_the_cited_facts_is_rejected_even_in_lower_case(self):
        """Tea exists in the dataset, but this insight is about Bread and Butter."""
        assert_rejected("Bread sells with Butter, and tea sells with them too.", RULE,
                        because="mentions 'tea', which is not in the cited evidence")  # fmt: skip
        assert check("Tea fell the most, by 20%.", TEA) == []

    def test_a_capital_at_the_start_of_a_sentence_does_not_hide_an_invented_name(self):
        assert_rejected("Croissants are your best seller.", BREAD, because="name not in the evidence: Croissants")
        assert_rejected("Bread sells well. Bagels sell even better.", BREAD, because="name not in the evidence: Bagels")
        # Ordinary openers, application words and names from the evidence may all start a sentence.
        for text in ("The top product is Bread.", "Consider promoting it.", "However, this is one product.",
                     "Bread is the top product.", "Revenue from it is INR 996.00.", "Overall it leads."):  # fmt: skip
            assert check(text, BREAD) == [], text

    def test_each_part_of_a_compound_is_judged_by_its_own_capital(self):
        kmeans = fact("segment.quality", "customers", "K-Means found groups with a silhouette score of 0.48.")
        assert check("Customer-level detail comes from K-Means, with a score of 0.48.", kmeans) == []
        assert_rejected("Bread-Bagel bundles could be tested.", BREAD, because="name not in the evidence: Bagel")
        assert_rejected("Tea-Scone bundles could be tested.", BREAD, because="name not in the evidence: Tea-Scone")

    def test_acronyms_and_brand_names_need_evidence(self):
        assert_rejected("This improves ROI.", RULE, because="name not in the evidence: ROI")
        assert check("The Apriori analysis found the pair.", RULE) == []  # named in the fact's source

    def test_application_vocabulary_and_sentence_starts_are_not_claims(self):
        assert check("See Product Analytics and Anomaly Detection in Bizlytics. Consider a bundle.", RULE) == []

    def test_the_owners_question_lends_words_but_not_numbers(self):
        question = "Did Bagels grow 50% last month?"
        text = "There is no product called Bagels in the evidence."
        assert "name not in the evidence: Bagels" in check(text)
        assert check(text, extra_vocabulary=[question]) == []
        assert_rejected("Yes, Bagels grew 50%.", extra_vocabulary=[question], because="number not in the evidence: 50%")


class TestWhoseFigureAndWhoIsFirst:
    """Every figure and name can be genuine and the sentence still false: the checks on how they are combined."""

    def test_a_figure_must_come_from_a_fact_about_the_item_the_sentence_names(self):
        assert check("Bread brought in INR 996.00 and Butter INR 812.00.", BREAD, BUTTER) == []
        # 812.00 is in the cited evidence, but it is Butter's figure.
        assert_rejected("Bread brought in INR 812.00.", BREAD, BUTTER,
                        because="number belongs to a different item than the one named: 812.00")  # fmt: skip
        assert_rejected("Butter makes up 26.1% of revenue.", BREAD, BUTTER,
                        because="number belongs to a different item than the one named: 26.1%")  # fmt: skip

    def test_a_figure_about_the_dataset_as_a_whole_is_not_a_figure_about_an_item(self):
        """Seen with a real 1B model: "Bread … representing 66.5% of the total revenue" — 66.5% is the top three's share."""
        assert_rejected("Bread generates the most revenue, accounting for INR 996.00, representing 66.5% of the total revenue.",
                        BREAD, CONCENTRATION, because="number belongs to a different item than the one named: 66.5%")  # fmt: skip
        # In a sentence of their own, figures about the whole dataset are fine.
        text = "Bread brought in INR 996.00. Overall revenue was INR 12,345.50, and the top 3 products account for 66.5% of it."
        assert check(text, BREAD, GROWTH, CONCENTRATION) == []

    def test_a_decimal_point_does_not_end_a_sentence(self):
        """Otherwise "996.00" would split into two sentences and the figure would lose the name it belongs to."""
        assert check("Bread brought in INR 996.00 in total. Butter brought in INR 812.00.", BREAD, BUTTER) == []
        assert_rejected("Bread brought in INR 996.00 in total. Bread also made INR 812.00.", BREAD, BUTTER,
                        because="number belongs to a different item")  # fmt: skip

    def test_an_insights_title_is_trusted_wording_for_any_name_in_it(self):
        assert check("Bread leads with 26.1% of revenue.", BREAD, extra_text=["Bread is the top-selling product with 26.1% of revenue"]) == []

    @pytest.mark.parametrize(
        "text",
        [
            "Bread is the top product.",
            "Bread is the best-selling product, ahead of Butter.",
            "The best seller is Bread.",
            "Bread has the highest revenue.",
            "Bread is the #1 product by revenue.",
            "Tea fell the most.",
            "Tea had the biggest decline.",
            "Bread is the top product, and Tea saw the largest drop.",
        ],
    )
    def test_a_superlative_passes_when_a_fact_establishes_it(self, text):
        assert check(text, BREAD, BUTTER, TEA, CONCENTRATION) == []

    def test_top_followed_by_a_count_ranks_nothing(self):
        third = fact("product.top.3", "products", "Butter is the #3 product by revenue with INR 700.00.", entities=["Butter"])
        assert check("Butter is in the top 3 products by revenue.", third) == []
        assert_rejected("Butter is the top product by revenue.", third, because="calls 'butter' the top")

    def test_a_count_in_the_insights_own_title_may_accompany_its_names(self):
        """The rule-written title "2 products show a rising sales trend: Coffee and Tea" counts its own subjects."""
        coffee = fact("product.rising.1", "products", "Coffee: revenue per week shows a statistically significant upward "
                      "trend (Mann-Kendall test, p = 0.028).", entities=["Coffee"])  # fmt: skip
        tea = fact("product.rising.2", "products", "Tea: revenue per week shows a statistically significant upward trend "
                   "(Mann-Kendall test, p = 0.041).", entities=["Tea"])  # fmt: skip
        title = "2 products show a rising sales trend: Coffee and Tea"
        assert violations(title, build_scope([coffee, tea], [coffee, tea], extra_text=[title])) == []
        assert violations("Coffee and Tea, 2 products, are trending upward.", build_scope([coffee, tea], [coffee, tea], extra_text=[title])) == []

    @pytest.mark.parametrize(
        ("text", "wrong"),
        [
            ("Butter is the top product.", "calls 'butter' the top"),  # it is #2
            ("Butter is the best seller, ahead of Bread.", "calls 'butter' the best"),
            ("The leading product is Butter.", "calls 'butter' the leading"),
            ("Tea is the top-selling product.", "calls 'tea' the top"),  # Tea is an extreme, but of decline
            ("Tea sells the most.", "calls 'tea' the most"),
            ("Bread had the biggest decline.", "calls 'bread' the biggest"),  # Bread is first by revenue, not by decline
            ("Bread grew the most.", "calls 'bread' the most"),
            ("Butter is the worst-selling product.", "calls 'butter' the worst"),  # no fact establishes a last place
            ("Bread is the top product and Butter the weakest.", "calls 'butter' the weakest"),
        ],
    )
    def test_a_superlative_without_such_a_fact_is_rejected(self, text, wrong):
        assert_rejected(text, BREAD, BUTTER, TEA, because=wrong)

    def test_a_fact_that_uses_the_same_superlative_supports_it(self):
        segment = fact("segment.1", "customers", "High-value customers: 14 customers (29.2% of customers). The median customer "
                       "in this group bought more recently than most.", entities=["High-value customers"])  # fmt: skip
        assert check("High-value customers bought more recently than most.", segment) == []
        assert_rejected("High-value customers are the largest group.", segment, because="calls 'high-value customers' the largest")

    def test_evidence_stored_without_the_extreme_marker_supports_no_superlative(self):
        """Older stored evidence: the rule-written text is shown instead of taking the model's word."""
        unmarked = {key: value for key, value in BREAD.items() if key != "extreme"}
        assert_rejected("Bread is the top product.", unmarked, because="calls 'bread' the top")
        assert check("Bread is the #1 product by revenue with INR 996.00.", unmarked) == []  # the fact's own words


class TestOverstatement:
    """Real figures read as more than they are — each case was written by a real 1B model during testing."""

    NO_TREND = fact("sales.trend", "sales", "Revenue per week shows no statistically significant upward or downward trend "
                    "over 8 weeks (Mann-Kendall test, p = 0.545).", source="Sales trend analysis")  # fmt: skip
    RISING = fact("product.rising.1", "products", "Coffee: revenue per week shows a statistically significant upward trend "
                  "(Mann-Kendall test, p = 0.028).", entities=["Coffee"], source="Product analytics")  # fmt: skip

    def test_a_level_is_not_a_change(self):
        """Tea made INR 48.00 in the last 30 days; it did not fall *by* INR 48.00."""
        assert_rejected("Tea fell by INR 48.00 in the last 30 days.", TEA,
                        because="states a change of 48.00, which the evidence does not give as a change")  # fmt: skip
        for text in ("Tea fell by 20% in the last 30 days.", "Tea fell from INR 60.00 to INR 48.00.",
                     "Tea revenue was 20% lower, at INR 48.00 against INR 60.00."):  # fmt: skip
            assert check(text, TEA) == [], text
        stated = fact("x", "sales", "Revenue fell by INR 65.00 in the last 30 days.")
        assert check("Revenue fell by INR 65.00.", stated) == []
        assert check("Bread and Butter appear together 2.5 times as often; that is higher by 2.5 times.", RULE) == []

    def test_significant_needs_a_test_that_found_significance(self):
        assert_rejected("Revenue rose significantly, by 14.2%.", GROWTH, because="calls something significant")
        assert_rejected("Revenue rose 14.2%, a significant increase.", GROWTH, self.NO_TREND, because="calls something significant")
        assert check("Coffee shows a statistically significant upward trend.", self.RISING) == []
        assert check("Revenue rose 14.2%; this is not a significant trend.", GROWTH, self.NO_TREND) == []

    def test_a_trend_needs_wording_that_reports_one(self):
        assert_rejected("Revenue rose 14.2%, indicating a positive trend in revenue.", GROWTH, self.NO_TREND,
                        because="describes a trend that its evidence does not report")  # fmt: skip
        assert_rejected("Revenue rose 14.2%, a sign of an upward trend.", GROWTH, because="describes a trend")
        assert check("Revenue rose 14.2%, but the weekly figures show no clear trend.", GROWTH, self.NO_TREND) == []
        assert check("Coffee is on an upward trend.", self.RISING) == []
        assert check("Coffee is on an upward trend.", self.RISING, extra_text=["Coffee shows a rising sales trend"]) == []

    def test_a_conditional_share_keeps_its_condition(self):
        """Seen with a real 1B model: "a 79% probability of a transaction including both" — 79% holds only for
        transactions that include Bread; 31.6% of all transactions include both."""
        for text in ("Bread and Butter are bought together, with a 79% probability of a transaction including both.",
                     "79% of transactions contain Bread and Butter."):  # fmt: skip
            assert_rejected(text, RULE, because="states 79% without the condition it holds under")
        for text in ("When a transaction includes Bread, it also includes Butter 79% of the time.",
                     "If a basket has Bread, there is a 79% chance it also has Butter.",
                     "Among transactions with Bread, 79% include Butter.",
                     "31.6% of transactions contain both Bread and Butter."):  # fmt: skip
            assert check(text, RULE) == [], text

    def test_no_sweeping_claims_beyond_the_period_the_evidence_covers(self):
        none_found = fact("anomaly.summary", "anomalies", "No unusual days were found in 60 days of sales history using "
                          "Isolation Forest.", source="Anomaly detection (Isolation Forest)")  # fmt: skip
        assert_rejected("Sales data shows a consistent pattern of sales throughout the year, with no significant "
                        "fluctuations or anomalies.", none_found, because="makes a sweeping claim ('consistent')")  # fmt: skip
        assert_rejected("Sales are always steady.", none_found, because="makes a sweeping claim ('always')")
        assert_rejected("Revenue rose 14.2%, a strong seasonal result.", GROWTH, because="makes a sweeping claim ('seasonal')")
        assert check("No unusual days were found in 60 days of sales history.", none_found) == []
        # Denied in its own clause, or the evidence's own word: fine.
        assert check("Revenue rose 14.2%; this does not adjust for seasons or holidays.", GROWTH) == []
        seasonal = fact("forecast.accuracy", "forecast", "The forecast uses the model Seasonal naive.")
        assert check("The forecast uses a seasonal naive model.", seasonal) == []


class TestCertaintyAndCausality:
    @pytest.mark.parametrize(
        "text",
        [
            "A bundle will increase revenue.",
            "This is guaranteed to work.",
            "Sales will reach a new high next week.",
            "A bundle will definitely help.",
            "Bundling them is certain to raise sales.",
            "It is a risk-free change.",
            "Bread will stay the best seller.",  # any verb: "will" states the future as a fact
            "Sales are going to rise.",
            "You'll see more Butter sold.",
        ],
    )
    def test_promises_are_rejected(self, text):
        assert_rejected(text, RULE, because="states a certainty")

    def test_saying_what_will_not_be_possible_is_not_a_promise(self):
        assert check("A bundle will not tell you why they are bought together.", RULE) == []

    @pytest.mark.parametrize(
        "text",
        [
            "Consider testing a bundle of Bread and Butter.",
            "Sales are forecast to be higher; that is an estimate.",
            "A bundle could be worth testing.",
        ],
    )
    def test_tentative_wording_passes(self, text):
        assert check(text, RULE) == []

    @pytest.mark.parametrize(
        ("text", "phrase"),
        [
            ("Butter sells because of Bread.", "because of"),
            ("Buying Bread causes customers to buy Butter.", "causes"),
            ("The increase was driven by Bread.", "driven by"),
            ("Sales rose due to the weekend.", "due to"),
            ("Bread led to more Butter sales.", "led to"),
            ("Thanks to Bread, Butter sells well.", "Thanks to"),
        ],
    )
    def test_causal_claims_are_rejected(self, text, phrase):
        assert_rejected(text, RULE, because=f"makes a causal claim: '{phrase}'")

    def test_saying_that_the_cause_is_unknown_is_not_a_causal_claim(self):
        assert check("The products are bought together; this does not show that one causes the other.", RULE) == []
        assert check("The data shows the spike, not what caused it.", ANOMALY) == []


class TestMissingData:
    def test_the_specifications_own_example(self):
        """Incorrect: "Your loyal customers prefer…". Correct: say that it cannot be assessed."""
        assert_rejected("Your loyal customers prefer Bread.", BREAD,
                        because="makes a customer-level claim without customer evidence")  # fmt: skip
        correct = "Customer-level behaviour cannot be assessed because customer identifiers are unavailable."
        assert check(correct, NO_CUSTOMERS) == [] and check(correct) == []

    def test_citing_the_unavailable_analysis_does_not_license_claims_about_it(self):
        assert_rejected("Your customers fall into clear segments.", NO_CUSTOMERS,
                        because="describes customers, which are unavailable for this dataset")  # fmt: skip
        assert_rejected("Repeat customers buy Bread most often.", NO_CUSTOMERS, BREAD, because="customer")

    def test_customer_evidence_allows_customer_statements(self):
        assert check("High-value customers are 14 customers who account for 65.2% of customer revenue.", SEGMENT) == []

    def test_saying_customers_buy_things_together_is_not_a_customer_level_claim(self):
        assert check("Customers who buy Bread often buy Butter too.", RULE) == []

    def test_other_unavailable_analyses_are_guarded_the_same_way(self):
        no_forecast = fact("forecast.unavailable", "forecast", "A sales forecast is unavailable for this dataset. "
                           "Needs at least 21 dates with sales; this dataset has 10.", available=False)  # fmt: skip
        scope = build_scope([no_forecast], [*ALL, no_forecast])
        assert any("describes forecast" in p for p in violations("The forecast points to a strong month.", scope))
        assert violations("A forecast is not available: it needs at least 21 dates with sales and this dataset has 10.", scope) == []

    def test_an_analysis_the_dataset_cannot_support_is_guarded_even_when_the_text_does_not_cite_it(self):
        """A summary of the sales figures must not slip in a prediction for a dataset that has no forecast."""
        no_forecast = fact("forecast.unavailable", "forecast", "A sales forecast is unavailable for this dataset. "
                           "Needs at least 21 dates with sales; this dataset has 10.", available=False)  # fmt: skip
        scope = build_scope([GROWTH], [GROWTH, BREAD, no_forecast])
        assert violations("Revenue was 14.2% higher than the 30 days before.", scope) == []
        problems = violations("Revenue was 14.2% higher and is expected to keep climbing.", scope)
        assert problems == ["describes forecast, which are unavailable for this dataset"]
        assert violations("Revenue was 14.2% higher. A forecast would need more history.", scope) == []
        # Where the dataset does have a forecast, the same sentence is judged by the other rules only.
        forecast = fact("forecast.total", "forecast", "The forecast for the next 7 days totals INR 2,900.00.")
        assert violations("Revenue was 14.2% higher and is expected to keep climbing.", build_scope([GROWTH], [GROWTH, forecast])) == []

    def test_a_negation_elsewhere_in_the_text_does_not_excuse_a_claim(self):
        """The sentence that makes the claim must itself say that the data is missing."""
        assert_rejected("Sales did not fall. Your loyal customers prefer Bread.", BREAD,
                        because="makes a customer-level claim without customer evidence")  # fmt: skip
        assert_rejected("Customer segmentation is unavailable. Your customers fall into clear segments.", NO_CUSTOMERS,
                        because="describes customers, which are unavailable for this dataset")  # fmt: skip
        assert check("Customer segmentation is unavailable. It needs a Customer ID column.", NO_CUSTOMERS) == []


class TestForm:
    def test_links_addresses_and_markup_are_rejected(self):
        for text in ("See https://example.com for more.", "Write to owner@example.com.", "<b>Bread</b> sells well.",
                     "[Bread](javascript:alert(1)) sells well.", "```Bread```"):  # fmt: skip
            assert_rejected(text, BREAD, because="contains a link, an address or markup")

    def test_overlong_and_empty_text_is_rejected(self):
        assert_rejected("Bread sells well. " * 100, BREAD, because="longer than")
        assert check("   ", BREAD) == ["empty text"]

    def test_a_fully_grounded_paragraph_passes_every_check_at_once(self):
        text = (
            "Bread and Butter are bought together in 31.6% of transactions (130 of 411). When a transaction includes "
            "Bread it also includes Butter 79% of the time. Consider testing a bundle; this shows the products are "
            "bought together, not that one causes the other."
        )
        assert check(text, RULE) == []


class TestUnnamedSuperlatives:
    """A superlative that names nothing still ranks something, so the evidence must use it."""

    def test_a_superlative_about_nothing_named_is_rejected(self):
        assert_rejected("Revenue rose 14.2%. This is the best result of any product.", GROWTH,
                        because="uses 'best' without a fact that establishes it")

    def test_a_superlative_the_evidence_itself_uses_is_allowed(self):
        assert not check("Tea fell the most over the last 30 days.", TEA)
