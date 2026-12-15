from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from groq import APIError, Groq
from streamlit.errors import StreamlitSecretNotFoundError


ROOT = Path(__file__).resolve().parent
SAMPLE_PATH = ROOT / "data" / "sample_restaurant_reviews.csv"
MODEL_NAME = "llama-3.3-70b-versatile"
ROOT_CAUSES = ("Food", "Delivery", "Packaging", "Price", "Other")
REQUIRED_COLUMNS = (
    "order_id",
    "restaurant",
    "delivery_minutes",
    "food_rating",
    "delivery_rating",
    "comment",
)
LOW_RATING_CUTOFF = 2
AI_BATCH_SIZE = 20


class DatasetValidationError(ValueError):
    """Raised when an uploaded CSV cannot support the requested analysis."""


class AIOutputError(ValueError):
    """Raised when the model response does not match the required schema."""


def validate_and_prepare(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        raise DatasetValidationError("The CSV has no data rows.")

    prepared = data.copy()
    prepared.columns = [str(column).strip() for column in prepared.columns]
    if prepared.columns.duplicated().any():
        raise DatasetValidationError("The CSV contains duplicate column names.")

    missing = [column for column in REQUIRED_COLUMNS if column not in prepared.columns]
    if missing:
        raise DatasetValidationError(
            "Missing required column(s): " + ", ".join(missing)
        )

    for column in ("order_id", "restaurant"):
        if prepared[column].isna().any():
            raise DatasetValidationError(f"Column '{column}' contains empty values.")
        prepared[column] = prepared[column].astype(str).str.strip()
        if prepared[column].eq("").any():
            raise DatasetValidationError(f"Column '{column}' contains empty values.")

    if prepared["order_id"].duplicated().any():
        raise DatasetValidationError("Column 'order_id' must contain unique values.")

    for column in ("food_rating", "delivery_rating", "delivery_minutes"):
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        if prepared[column].isna().any():
            raise DatasetValidationError(
                f"Column '{column}' must contain numeric values in every row."
            )

    for column in ("food_rating", "delivery_rating"):
        if not prepared[column].between(1, 5).all():
            raise DatasetValidationError(
                f"Column '{column}' must contain ratings from 1 to 5."
            )

    if (prepared["delivery_minutes"] < 0).any():
        raise DatasetValidationError(
            "Column 'delivery_minutes' cannot contain negative values."
        )

    prepared["comment"] = prepared["comment"].fillna("").astype(str).str.strip()
    prepared["overall_rating"] = prepared[
        ["food_rating", "delivery_rating"]
    ].mean(axis=1)
    return prepared


def read_csv_bytes(csv_bytes: bytes) -> pd.DataFrame:
    try:
        raw_data = pd.read_csv(io.BytesIO(csv_bytes))
    except pd.errors.EmptyDataError as error:
        raise DatasetValidationError("The uploaded CSV is empty.") from error
    except pd.errors.ParserError as error:
        raise DatasetValidationError(
            "The file could not be parsed as a valid CSV."
        ) from error
    except UnicodeDecodeError as error:
        raise DatasetValidationError(
            "The CSV must use a supported text encoding such as UTF-8."
        ) from error
    return validate_and_prepare(raw_data)


def filter_reviews(
    data: pd.DataFrame, restaurant: str, minimum_rating: float
) -> pd.DataFrame:
    filtered = data
    if restaurant != "All restaurants":
        filtered = filtered.loc[filtered["restaurant"].eq(restaurant)]
    return filtered.loc[filtered["overall_rating"].ge(minimum_rating)].copy()


def is_low_rated(data: pd.DataFrame) -> pd.Series:
    return data["food_rating"].le(LOW_RATING_CUTOFF) | data[
        "delivery_rating"
    ].le(LOW_RATING_CUTOFF)


def restaurant_scorecards(data: pd.DataFrame) -> pd.DataFrame:
    return (
        data.groupby("restaurant", as_index=False)
        .agg(
            review_count=("order_id", "count"),
            average_rating=("overall_rating", "mean"),
            average_food_rating=("food_rating", "mean"),
            average_delivery_rating=("delivery_rating", "mean"),
            average_delivery_minutes=("delivery_minutes", "mean"),
        )
        .sort_values("average_rating", ascending=False)
        .reset_index(drop=True)
    )


def delivery_rating_correlation(data: pd.DataFrame) -> float | None:
    if len(data) < 2:
        return None
    correlation = data["delivery_minutes"].corr(data["overall_rating"])
    if pd.isna(correlation):
        return None
    return float(correlation)


def _read_env_key() -> str | None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip() == "GROQ_API_KEY":
            return value.strip().strip("\"'")
    return None


def get_groq_api_key() -> str | None:
    key = os.environ.get("GROQ_API_KEY") or _read_env_key()
    if key:
        return key
    try:
        secret = st.secrets.get("GROQ_API_KEY")
    except StreamlitSecretNotFoundError:
        return None
    return str(secret).strip() if secret else None


def load_prompt(prompt_name: str) -> str:
    return (ROOT / "prompts" / prompt_name).read_text(encoding="utf-8")


def call_json_model(
    client: Groq, system_prompt: str, input_data: dict[str, Any]
) -> dict[str, Any]:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(input_data, ensure_ascii=False),
            },
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    if not response.choices or response.choices[0].message is None:
        raise AIOutputError("Groq returned no usable response choices.")
    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise AIOutputError("Groq returned an empty response.")
    try:
        parsed = json.loads(content or "")
    except json.JSONDecodeError as error:
        raise AIOutputError("Groq returned invalid JSON.") from error
    if not isinstance(parsed, dict):
        raise AIOutputError("Groq returned JSON in an unexpected format.")
    return parsed


def _validate_id_list(
    items: Any, expected_ids: list[str], collection_name: str
) -> dict[str, dict[str, Any]]:
    if not isinstance(items, list):
        raise AIOutputError(f"Groq output is missing the '{collection_name}' list.")
    by_id: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            raise AIOutputError(f"Groq returned an invalid item in '{collection_name}'.")
        order_id = item.get("order_id")
        if not isinstance(order_id, str) or order_id in by_id:
            raise AIOutputError(
                f"Groq returned a missing or duplicate order_id in '{collection_name}'."
            )
        by_id[order_id] = item
    if set(by_id) != set(expected_ids):
        raise AIOutputError(
            f"Groq output did not contain exactly the expected reviews in "
            f"'{collection_name}'."
        )
    return by_id


def classify_low_rated_reviews(
    low_reviews: pd.DataFrame, client: Groq
) -> pd.DataFrame:
    if low_reviews.empty:
        result = low_reviews.copy()
        result["root_cause"] = pd.Series(dtype="object")
        return result

    labelled_parts: list[pd.DataFrame] = []
    with_comments = low_reviews.loc[low_reviews["comment"].str.strip().ne("")]
    blank_comments = low_reviews.loc[low_reviews["comment"].str.strip().eq("")].copy()
    blank_comments["root_cause"] = "Other"
    if not blank_comments.empty:
        labelled_parts.append(blank_comments)

    prompt = load_prompt("root_cause.md")
    prompt_columns = [
        "order_id",
        "restaurant",
        "food_rating",
        "delivery_rating",
        "comment",
    ]
    for start in range(0, len(with_comments), AI_BATCH_SIZE):
        batch = with_comments.iloc[start : start + AI_BATCH_SIZE]
        payload = {
            "reviews": batch[prompt_columns].to_dict(orient="records"),
        }
        response = call_json_model(client, prompt, payload)
        expected_ids = batch["order_id"].astype(str).tolist()
        returned = _validate_id_list(
            response.get("classifications"), expected_ids, "classifications"
        )
        labels: list[str] = []
        for order_id in expected_ids:
            label = returned[order_id].get("root_cause")
            if label not in ROOT_CAUSES:
                raise AIOutputError(
                    f"Groq returned an unsupported root cause for order {order_id}."
                )
            labels.append(label)
        labelled_batch = batch.copy()
        labelled_batch["root_cause"] = labels
        labelled_parts.append(labelled_batch)

    return pd.concat(labelled_parts).sort_index()


def generate_improvement_note(
    data: pd.DataFrame, labelled_reviews: pd.DataFrame, client: Groq, scope: str
) -> list[str]:
    cause_counts = (
        labelled_reviews["root_cause"]
        .value_counts()
        .reindex(ROOT_CAUSES, fill_value=0)
        .astype(int)
        .to_dict()
    )
    payload = {
        "scope": scope,
        "review_count": int(data["order_id"].count()),
        "average_rating": round(float(data["overall_rating"].mean()), 2),
        "average_food_rating": round(float(data["food_rating"].mean()), 2),
        "average_delivery_rating": round(
            float(data["delivery_rating"].mean()), 2
        ),
        "average_delivery_minutes": round(
            float(data["delivery_minutes"].mean()), 1
        ),
        "low_rating_root_cause_counts": cause_counts,
    }
    response = call_json_model(client, load_prompt("improvement_note.md"), payload)
    actions = response.get("actions")
    if (
        not isinstance(actions, list)
        or len(actions) != 3
        or any(not isinstance(action, str) or not action.strip() for action in actions)
    ):
        raise AIOutputError(
            "Groq did not return exactly three non-empty improvement actions."
        )
    return [action.strip() for action in actions]


def generate_replies(
    low_reviews: pd.DataFrame, client: Groq
) -> list[dict[str, str]]:
    reply_candidates = low_reviews.loc[low_reviews["comment"].str.strip().ne("")]
    selected = reply_candidates.nsmallest(5, "overall_rating", keep="first")
    if selected.empty:
        return []

    prompt_columns = [
        "order_id",
        "restaurant",
        "food_rating",
        "delivery_rating",
        "comment",
    ]
    expected_ids = selected["order_id"].astype(str).tolist()
    response = call_json_model(
        client,
        load_prompt("replies.md"),
        {"reviews": selected[prompt_columns].to_dict(orient="records")},
    )
    returned = _validate_id_list(response.get("replies"), expected_ids, "replies")
    replies: list[dict[str, str]] = []
    for order_id in expected_ids:
        reply = returned[order_id].get("reply")
        if not isinstance(reply, str) or not reply.strip():
            raise AIOutputError(f"Groq returned an empty reply for order {order_id}.")
        replies.append({"order_id": order_id, "reply": reply.strip()})
    return replies


def analyse_reviews(
    data: pd.DataFrame, client: Groq, scope: str
) -> tuple[pd.DataFrame, list[str], list[dict[str, str]]]:
    low_reviews = data.loc[is_low_rated(data)].copy()
    labelled_reviews = classify_low_rated_reviews(low_reviews, client)
    actions = generate_improvement_note(data, labelled_reviews, client, scope)
    replies = generate_replies(low_reviews, client)
    return labelled_reviews, actions, replies


def _data_fingerprint(data: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(data, index=True).values.tobytes())
    digest.update("|".join(data.columns).encode("utf-8"))
    return digest.hexdigest()


def _render_dashboard(data: pd.DataFrame) -> None:
    scorecards = restaurant_scorecards(data)
    average_rating = float(data["overall_rating"].mean())
    average_food = float(data["food_rating"].mean())
    average_delivery = float(data["delivery_rating"].mean())
    correlation = delivery_rating_correlation(data)
    low_count = int(is_low_rated(data).sum())

    st.subheader("At a glance")
    metrics = st.columns(5)
    metrics[0].metric("Filtered reviews", f"{len(data):,}")
    metrics[1].metric("Average rating", f"{average_rating:.2f} / 5")
    metrics[2].metric("Food rating", f"{average_food:.2f} / 5")
    metrics[3].metric("Delivery rating", f"{average_delivery:.2f} / 5")
    metrics[4].metric("Low-rated reviews", f"{low_count:,}")
    if correlation is None:
        st.caption("Delivery-time/rating correlation is unavailable for this selection.")
    else:
        st.caption(
            "Pearson correlation between delivery minutes and the mean of food and "
            f"delivery ratings: **{correlation:.3f}** "
            f"(n={len(data):,}; computed with pandas)."
        )

    st.subheader("Restaurant scorecards")
    st.dataframe(
        scorecards.style.format(
            {
                "average_rating": "{:.2f}",
                "average_food_rating": "{:.2f}",
                "average_delivery_rating": "{:.2f}",
                "average_delivery_minutes": "{:.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Restaurant Feedback Insights",
        page_icon="🍽️",
        layout="wide",
    )
    st.title("Restaurant Feedback Insights")
    st.write(
        "Explore ratings and delivery trends, then use Groq AI to classify low-rated "
        "feedback and draft practical responses."
    )
    st.warning(
        "Use only data you are permitted to share. Review text selected for AI "
        "analysis is sent to Groq; do not upload personal, confidential, or "
        "sensitive information."
    )

    uploaded_file = st.file_uploader("Upload a restaurant review CSV", type=["csv"])
    try:
        if uploaded_file is None:
            data = validate_and_prepare(pd.read_csv(SAMPLE_PATH))
            st.caption("Showing the bundled sample CSV. Upload a file to replace it.")
        else:
            data = read_csv_bytes(uploaded_file.getvalue())
    except (DatasetValidationError, OSError, pd.errors.ParserError) as error:
        st.error(f"Could not load this CSV: {error}")
        return

    st.subheader("CSV preview")
    st.dataframe(data.drop(columns=["overall_rating"]), use_container_width=True)

    restaurant_options = ["All restaurants"] + sorted(data["restaurant"].unique())
    selected_restaurant = st.selectbox("Restaurant", restaurant_options)
    minimum_rating = st.slider(
        "Minimum average review rating",
        min_value=1.0,
        max_value=5.0,
        value=1.0,
        step=0.5,
    )
    filtered = filter_reviews(data, selected_restaurant, minimum_rating)
    if filtered.empty:
        st.info("No reviews match these filters. Adjust the restaurant or rating filter.")
        return

    _render_dashboard(filtered)
    st.subheader("Filtered reviews")
    st.dataframe(
        filtered.drop(columns=["overall_rating"]),
        use_container_width=True,
        hide_index=True,
    )

    low_reviews = filtered.loc[is_low_rated(filtered)]
    st.subheader("Root-cause analysis")
    st.caption(
        f"{len(low_reviews):,} reviews have a food or delivery rating of "
        f"{LOW_RATING_CUTOFF} or lower."
    )
    confirm_data = st.checkbox(
        "I confirm this data contains no personal or confidential information "
        "and may be sent to Groq for analysis."
    )
    if st.button(
        "Analyze feedback with Groq",
        type="primary",
        disabled=not confirm_data,
    ):
        st.session_state.pop("analysis_result", None)
        api_key = get_groq_api_key()
        if not api_key:
            st.error(
                "GROQ_API_KEY is not configured. Add it to .env for local use or "
                "to Streamlit Community Cloud app Secrets."
            )
        else:
            client = Groq(api_key=api_key)
            scope = (
                "all restaurants"
                if selected_restaurant == "All restaurants"
                else selected_restaurant
            )
            try:
                with st.spinner("Classifying feedback and drafting recommendations..."):
                    labels, actions, replies = analyse_reviews(
                        filtered, client, scope
                    )
                st.session_state["analysis_result"] = {
                    "fingerprint": _data_fingerprint(filtered),
                    "labels": labels,
                    "actions": actions,
                    "replies": replies,
                }
            except APIError as error:
                st.error(
                    "The Groq API request failed. Check your API key, account limits, "
                    f"network connection, and model availability. Details: {error}"
                )
            except AIOutputError as error:
                st.error(
                    "Groq returned a response that could not be safely used: "
                    f"{error} Please retry or inspect the prompt/model configuration."
                )

    result = st.session_state.get("analysis_result")
    fingerprint = _data_fingerprint(filtered)
    if result and result["fingerprint"] != fingerprint:
        st.info("Filters or data changed. Run the AI analysis again for this selection.")
    elif result:
        labels = result["labels"]
        actions = result["actions"]
        replies = result["replies"]
        if labels.empty:
            st.info("No low-rated reviews match this selection.")
        else:
            st.dataframe(
                labels[
                    [
                        "order_id",
                        "restaurant",
                        "food_rating",
                        "delivery_rating",
                        "comment",
                        "root_cause",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
            cause_counts = (
                labels["root_cause"]
                .value_counts()
                .reindex(ROOT_CAUSES, fill_value=0)
                .rename("reviews")
            )
            st.bar_chart(cause_counts)

        st.subheader("Improvement note")
        for index, action in enumerate(actions, start=1):
            st.markdown(f"{index}. {action}")
        note_text = "Restaurant improvement actions\n\n" + "\n".join(
            f"{index}. {action}" for index, action in enumerate(actions, start=1)
        )
        st.download_button(
            "Download improvement note",
            data=note_text,
            file_name="restaurant_improvement_note.txt",
            mime="text/plain",
        )

        st.subheader("Replies to the most negative comments")
        if not replies:
            st.info("There are no non-empty low-rated comments to reply to.")
        else:
            reply_frame = pd.DataFrame(replies)
            st.dataframe(reply_frame, use_container_width=True, hide_index=True)
            st.download_button(
                "Download drafted replies",
                data=reply_frame.to_csv(index=False),
                file_name="restaurant_review_replies.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
