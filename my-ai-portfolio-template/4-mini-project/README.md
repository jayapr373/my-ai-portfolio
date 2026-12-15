# Restaurant Feedback Insights

A Streamlit dashboard for restaurant feedback CSVs. It uses pandas for every
filter, count, average, scorecard, root-cause total, and delivery-time
correlation. Groq is used only to label the selected low-rated comments and
draft human-reviewable improvement actions and replies.

## Dataset and problem

The bundled `data/sample_restaurant_reviews.csv` is the 500-row
`food_delivery_orders (2).csv` supplied in the project workspace. It includes
restaurant name, delivery minutes, separate food and delivery ratings, and
review text. It is included to make the app testable without uploading a file.
Do not upload real personal, confidential, or sensitive data.

Required CSV columns are `order_id`, `restaurant`, `delivery_minutes`,
`food_rating`, `delivery_rating`, and `comment`. Ratings must be numeric from
1 through 5; delivery minutes must be non-negative; order IDs must be unique.
An empty comment is accepted and labeled `Other` when its rating is low.

## AI workflow and prompts

1. Upload a CSV (or use the bundled sample), preview it, then filter by
   restaurant and minimum average rating.
2. The average review rating is the mean of food and delivery ratings. A review
   is low-rated if either component is 2 or below.
3. Only low-rated rows and the five columns needed for classification or replies
   are sent to Groq. Empty comments are not sent to the model. The improvement
   note receives pandas-computed summary values and root-cause counts, not raw
   reviews or the full CSV.
4. The prompts in `prompts/` ask for one of Food, Delivery, Packaging, Price,
   or Other; exactly three practical improvement actions; and replies to the
   five most negative non-empty low-rated comments. Replies must not identify
   or blame delivery partners or individual staff.
5. Model output is schema-checked. API errors or invalid output are surfaced in
   the UI; the app does not silently substitute generated results.

Model configured: `llama-3.3-70b-versatile` through the Groq API. Configure
`GROQ_API_KEY` in `.env` for local use or in Streamlit Community Cloud app
Secrets. The key must never be committed.

## Run locally

Install dependencies with `pip install -r requirements.txt`, copy
`.env.example` to `.env`, and set your own Groq API key. Start the app with:

```powershell
streamlit run app.py
```

The app has not been started as part of this implementation.

## Tests and prompt iteration

Run the offline regression tests with:

```powershell
python -m unittest -v
```

Results and the prompt iteration report are recorded in [test-log.md](test-log.md).
The regression tests do not make a live Groq request. A manual audit of actual
model labels and end-to-end Groq response quality requires an authorized API
key and must be completed before treating those labels as validated.

## Responsible AI checks

- The app requires confirmation that the selected data is appropriate to send
  to Groq and warns against personal or confidential data.
- Only the minimum needed columns and low-rated review rows are sent; blank
  comments are never sent.
- AI output is a draft and should be reviewed before publishing or acting on it.
- The model is instructed not to invent facts or blame delivery partners or
  individual workers.
- Ratings and quantitative summaries are computed locally with pandas, not by
  the model. Root-cause labels are advisory and may be incorrect.

## Streamlit Community Cloud deployment

1. Push this project to a GitHub repository, including `app.py`,
   `requirements.txt`, `data/`, and `prompts/`. Do not push `.env` or
   `.streamlit/secrets.toml`.
2. Create a Community Cloud app using `app.py` as the entry point.
3. Add `GROQ_API_KEY` under the app's **Settings → Secrets**.
4. Deploy and test the bundled sample end-to-end.

**Live app:** Not deployed yet. Add the published Community Cloud URL here after
deployment; no live link or GitHub repository was available in this workspace.
