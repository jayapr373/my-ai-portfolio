import json
import unittest
from types import SimpleNamespace

import pandas as pd

from app import (
    AIOutputError,
    DatasetValidationError,
    classify_low_rated_reviews,
    delivery_rating_correlation,
    filter_reviews,
    generate_replies,
    is_low_rated,
    load_prompt,
    read_csv_bytes,
    restaurant_scorecards,
    validate_and_prepare,
)


def review_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "order_id": "A1",
                "restaurant": "Cafe A",
                "delivery_minutes": 20,
                "food_rating": 5,
                "delivery_rating": 1,
                "comment": "The food was lovely.",
            },
            {
                "order_id": "A2",
                "restaurant": "Cafe A",
                "delivery_minutes": 40,
                "food_rating": 2,
                "delivery_rating": 2,
                "comment": "",
            },
            {
                "order_id": "B1",
                "restaurant": "Cafe B",
                "delivery_minutes": 30,
                "food_rating": 4,
                "delivery_rating": 5,
                "comment": "Excellent.",
            },
        ]
    )


class FakeClient:
    def __init__(self, response: dict):
        message = SimpleNamespace(content=json.dumps(response))
        completion = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )
        self.completion = completion
        self.calls = []

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.completion


class DatasetTests(unittest.TestCase):
    def test_sample_file_has_valid_schema_and_rows(self):
        with open("data/sample_restaurant_reviews.csv", "rb") as sample:
            data = read_csv_bytes(sample.read())
        self.assertEqual(len(data), 500)
        self.assertIn("overall_rating", data.columns)

    def test_empty_csv_is_rejected(self):
        with self.assertRaisesRegex(DatasetValidationError, "empty"):
            read_csv_bytes(b"")

    def test_empty_data_rows_are_rejected(self):
        with self.assertRaisesRegex(DatasetValidationError, "no data rows"):
            validate_and_prepare(pd.DataFrame())

    def test_missing_required_column_is_reported(self):
        data = review_rows().drop(columns=["comment"])
        with self.assertRaisesRegex(DatasetValidationError, "comment"):
            validate_and_prepare(data)

    def test_whitespace_in_headers_is_normalized(self):
        data = review_rows().rename(columns={"comment": " comment "})
        prepared = validate_and_prepare(data)
        self.assertIn("comment", prepared.columns)

    def test_rating_out_of_range_is_rejected(self):
        data = review_rows()
        data.loc[0, "food_rating"] = 6
        with self.assertRaisesRegex(DatasetValidationError, "1 to 5"):
            validate_and_prepare(data)

    def test_composite_average_and_scorecards_use_pandas_values(self):
        prepared = validate_and_prepare(review_rows())
        self.assertEqual(prepared.loc[0, "overall_rating"], 3.0)
        card = restaurant_scorecards(prepared).set_index("restaurant")
        self.assertEqual(card.loc["Cafe A", "review_count"], 2)
        self.assertEqual(card.loc["Cafe A", "average_rating"], 2.5)

    def test_delivery_time_correlation_is_computed(self):
        data = pd.DataFrame(
            {
                "delivery_minutes": [10, 20, 30],
                "overall_rating": [5, 3, 1],
            }
        )
        self.assertAlmostEqual(delivery_rating_correlation(data), -1.0)

    def test_correlation_is_unavailable_for_constant_delivery_time(self):
        data = pd.DataFrame(
            {"delivery_minutes": [10, 10], "overall_rating": [2, 4]}
        )
        self.assertIsNone(delivery_rating_correlation(data))

    def test_restaurant_and_minimum_rating_filters_are_applied(self):
        prepared = validate_and_prepare(review_rows())
        filtered = filter_reviews(prepared, "Cafe A", 3.0)
        self.assertEqual(filtered["order_id"].tolist(), ["A1"])

    def test_delivery_rating_one_is_low_even_when_food_rating_is_five(self):
        prepared = validate_and_prepare(review_rows())
        self.assertTrue(is_low_rated(prepared).iloc[0])


class AITests(unittest.TestCase):
    def test_prompt_explicitly_handles_food_praise_with_delivery_rating_one(self):
        prompt = load_prompt("root_cause.md")
        self.assertIn(
            "if delivery_rating is 2 or lower and the comment praises food",
            prompt,
        )

    def test_blank_low_rating_comment_is_other_without_an_api_call(self):
        data = validate_and_prepare(review_rows()).iloc[[1]]
        client = FakeClient({"classifications": []})
        result = classify_low_rated_reviews(data, client)
        self.assertEqual(result["root_cause"].tolist(), ["Other"])
        self.assertEqual(client.calls, [])

    def test_classification_payload_contains_only_required_review_fields(self):
        data = validate_and_prepare(review_rows()).iloc[[0]]
        client = FakeClient(
            {
                "classifications": [
                    {"order_id": "A1", "root_cause": "Delivery"}
                ]
            }
        )
        result = classify_low_rated_reviews(data, client)
        self.assertEqual(result["root_cause"].tolist(), ["Delivery"])
        submitted = json.loads(client.calls[0]["messages"][1]["content"])
        self.assertEqual(
            set(submitted["reviews"][0]),
            {
                "order_id",
                "restaurant",
                "food_rating",
                "delivery_rating",
                "comment",
            },
        )

    def test_unknown_root_cause_is_rejected(self):
        data = validate_and_prepare(review_rows()).iloc[[0]]
        client = FakeClient(
            {"classifications": [{"order_id": "A1", "root_cause": "Staff"}]}
        )
        with self.assertRaisesRegex(AIOutputError, "unsupported root cause"):
            classify_low_rated_reviews(data, client)

    def test_missing_classification_id_is_rejected(self):
        data = validate_and_prepare(review_rows()).iloc[[0]]
        client = FakeClient({"classifications": []})
        with self.assertRaisesRegex(AIOutputError, "exactly the expected"):
            classify_low_rated_reviews(data, client)

    def test_invalid_json_response_is_rejected(self):
        data = validate_and_prepare(review_rows()).iloc[[0]]
        client = FakeClient({})
        client.completion.choices[0].message.content = "not JSON"
        with self.assertRaisesRegex(AIOutputError, "invalid JSON"):
            classify_low_rated_reviews(data, client)

    def test_replies_are_selected_from_five_most_negative_nonempty_comments(self):
        data = pd.DataFrame(
            [
                {
                    "order_id": f"R{i}",
                    "restaurant": "Cafe",
                    "food_rating": i,
                    "delivery_rating": i,
                    "overall_rating": float(i),
                    "comment": f"Review {i}",
                }
                for i in range(1, 7)
            ]
        )
        expected = [f"R{i}" for i in range(1, 6)]
        client = FakeClient(
            {
                "replies": [
                    {"order_id": order_id, "reply": "Thank you for sharing."}
                    for order_id in expected
                ]
            }
        )
        replies = generate_replies(data, client)
        self.assertEqual([reply["order_id"] for reply in replies], expected)
        submitted = json.loads(client.calls[0]["messages"][1]["content"])
        self.assertEqual(len(submitted["reviews"]), 5)

    def test_no_nonempty_comments_produces_no_replies(self):
        data = validate_and_prepare(review_rows()).iloc[[1]]
        client = FakeClient({"replies": []})
        self.assertEqual(generate_replies(data, client), [])
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
