# Test log

## Offline automated run

Command: `python -m unittest -v`

Final local result: **19 passed, 0 failed**. The suite ran against the bundled
sample and focused fixtures. It does not call Groq and therefore does not
measure the model's real-world classification or reply quality.

| Test input / check | Result |
|---|---|
| Bundled 500-row CSV loads with required schema | PASS |
| Zero-byte CSV is rejected with a clear error | PASS |
| CSV with no data rows is rejected | PASS |
| Missing required comment column is identified | PASS |
| Whitespace around a column header is normalized | PASS |
| Rating outside 1–5 is rejected | PASS |
| Composite score and restaurant scorecard averages | PASS |
| Delivery-time/rating correlation | PASS |
| Correlation unavailable when delivery time is constant | PASS |
| Restaurant and minimum-rating filters | PASS |
| Food rating 5 with delivery rating 1 remains low-rated | PASS |
| Empty low-rated comment is labeled Other without an API request | PASS |
| Classification payload contains only the required fields | PASS |
| Unsupported root-cause label is rejected | PASS |
| Missing model classification is rejected | PASS |
| Malformed JSON model output is rejected | PASS |
| Prompt includes the delivery-1/food-praise edge-case rule | PASS |
| Replies select up to five most negative non-empty reviews | PASS |
| No non-empty comments yields no reply requests | PASS |

## One prompt change and re-test

I made one focused change to `prompts/root_cause.md`: added explicit precedence
for a low delivery component rating when the review praises food, including the
delivery-rating-2-or-lower case. Before that change, the new edge-case prompt
regression test failed (17 existing checks passed; 1 prompt check failed).
After the change, all 18 checks then present passed; the final suite is now 19/19
after adding a malformed-JSON validation test.

This helped make the intended instruction explicit and made its offline
regression test pass. **Whether it improves actual Groq labels is unverified**:
no API key was configured, so no live before/after model comparison was run.

## Manual 15-label spot-check

I manually reviewed the review text and component ratings for 15 low-rated
sample rows against the five-category rubric. The right-hand column is a
manually assigned expected label, **not an AI prediction**. Because no Groq key
was configured, generated labels were unavailable for agreement scoring; the
required human comparison against live model output remains pending.

| Order ID | Manual expected label | Basis |
|---|---|---|
| ORD00015 | Other | Positive generic comment; no specific issue described |
| ORD00019 | Delivery | Explicitly reports a long delay while praising taste |
| ORD00031 | Food | Portion was too small |
| ORD00042 | Other | Comment is empty |
| ORD00046 | Delivery | Reports waiting a long time while praising food |
| ORD00048 | Other | Generic “average experience” with no specific cause |
| ORD00049 | Delivery | Explicit delivery delay |
| ORD00063 | Delivery | Arrival was much later than expected |
| ORD00068 | Food | Portion was too small |
| ORD00081 | Food | Food was bland |
| ORD00087 | Delivery | Food praise does not explain the low delivery rating |
| ORD00094 | Other | Comment is empty |
| ORD00100 | Delivery | Explicit delivery delay; also mentions cold food |
| ORD00106 | Other | “It was okay” does not identify a cause |
| ORD00116 | Food | Portion was too small |

## Live checks not performed

- Groq API connectivity, model response quality, and actual generated label
  accuracy: **not run; requires a valid `GROQ_API_KEY`**.
- Streamlit browser/UI and Community Cloud deployment: **not run/deployed**.
