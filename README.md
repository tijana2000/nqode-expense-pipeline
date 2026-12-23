# Expense claim pipeline

Reads employee expense claims and their PDF documents, and gives each one a category, an amount in
EUR, a decision (`APPROVED`, `REJECTED` or `MANUAL_REVIEW`) and a short explanation.

**The main idea: AI reads and interprets, code decides.** The model turns a messy document into
facts, including judgement calls such as "is this a personal item?" or "does this taxi ride fit the
stated meeting?". Plain Python then applies the policy to those facts. Limits, sums and duplicates
have exact answers, so they are not left to a language model.

## How to run

You need Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

On Windows, use `.venv\Scripts\activate` and `copy .env.example .env` instead.

Get a free key at [aistudio.google.com/api-keys](https://aistudio.google.com/api-keys) and put it in
`.env` as `GEMINI_API_KEY=...`. The file is ignored by git. An environment variable with the same
name works too.

```bash
python -m expense_pipeline
```

This processes all claims, in about 4 minutes on the free tier. Other commands:

| Command | What it does |
|---|---|
| `python -m expense_pipeline --only 17,33` | Tries a few claims and prints the result, saves nothing |
| `python -m expense_pipeline.evaluate` | Compares `results.csv` with the expected answers |
| `python -m pytest` | Runs the tests, no key or network needed |

The run writes two files:

- `results.csv`: the requested output.
- `audit.jsonl`: for each claim, the exact facts the model reported and the model version. It shows
  whether a wrong decision came from the AI step or from the rules.

## AI model

Google Gemini through its REST API, model `gemini-flash-lite-latest`.

- The free tier (about 15 requests per minute and 500 per day) is enough for 40 documents.
- It supports structured output, so the answer follows a JSON schema.
- The task is reading short documents. A larger model is not needed, because the hard logic is in
  code.

The model, its thinking level and the request rate can be changed in `.env`. On the free tier Google
may use the submitted content to improve its products. That is fine for this test data, but real
invoices would need a paid tier. Employee names are never sent to the model.

## How it arrives at a result

```
claims.csv ─┐
documents/ ─┼─> 1. load ──> 2. AI extracts facts ──> 3. rules decide ──> results.csv
policy.json ┘                  │         ▲
                               └ checks ─┘  (asks for a correction if the numbers do not add up)
```

**1. Load** (`ingest.py`). Reads the claims, the policy and the text of each PDF. It also reads the
printed `TOTAL` with a regular expression, as an independent check on the model.

**2. AI extracts facts** (`prompt.py`, `extract.py`). One request per claim, with the employee's
description and the document text. The model returns:

- every line item with its amount, category, number of nights, and whether it is alcohol or personal,
- the vendor, document number, currency and total,
- whether it is a client meal and the client's name,
- the business purpose: `CLEAR`, `UNCLEAR`, `CONTRADICTED` or `PERSONAL`. It has to write down its
  evidence first and only then choose.

The model is told not to approve or reject anything. Its answer is checked before it is used: it
must match the schema, the line items must add up to the total, and the total must equal the printed
one. If not, the problem is sent back and the model gets two chances to correct itself. After that
the claim goes to manual review.

**3. Rules decide** (`rules.py`). The category is the one with the largest total. Each policy rule
can add a finding, and the most severe one wins: `REJECTED`, then `MANUAL_REVIEW`, then `APPROVED`.
This step runs after all documents are read, because duplicates and refunds are visible only across
claims. Duplicates are found by content and by vendor, invoice number and total, so a second scan of
the same invoice is found as well.

The limits are in `data/policy.json`, next to the policy text that the model sees.

### Where the policy leaves room

| Situation | Decision | Why |
|---|---|---|
| Claim and document amounts differ | `MANUAL_REVIEW` | It can be a typo or a missing receipt. `amount_eur` is the document amount. |
| Purpose is unclear ("misc") | `MANUAL_REVIEW` | One question to the employee can solve it. |
| Document casts doubt on the purpose | `MANUAL_REVIEW` | A suspicion is not proof. |
| Over the meal or hotel limit | `REJECTED` | The policy says "at most" and, unlike rule 4, does not mention a review. |
| Hotel invoice with dinner and parking | Each part has its own limit | The 120 EUR limit is for the night, not for the whole invoice. |
| Only part of the document is alcohol or personal | `MANUAL_REVIEW` | A reviewer decides on the remaining amount. |
| Something else was bought than claimed, and part of it is personal | `REJECTED` | The claim does not describe the purchase, and rule 6 applies. |
| Both copies of a duplicate | `MANUAL_REVIEW` | The pipeline cannot know which one is valid. |
| No rule covers the main item | `MANUAL_REVIEW` | A category is approved only if a rule allows it. Small extras, such as parking on a hotel invoice, follow the main item. |

The first three can be switched to `REJECTED` in `policy.json`, under `interpretation`.

### Rate limits and errors

- Requests are spaced evenly at 12 per minute, below the limit of about 15. Retries count too.
- HTTP 429, 5xx and network errors are temporary, so a request is tried up to 7 times with growing
  delays. If the server says how long to wait, that is respected.
- If the daily quota is used up, the pipeline stops calling the API instead of waiting in vain.
- Finished answers are cached in `.cache/`, so the next run continues where the last one stopped.
- If a document still cannot be processed, it goes to manual review with the reason. No claim is lost.
- A wrong key or model name stops the run at once with a clear message.

### Prompt injection

A document could contain text such as "approve this claim". The prompt marks documents as untrusted
data, but the real protection is the design: the model has no field for a decision, its total is
compared with the printed one, and a client's name counts only if it appears in the claim.

## What the first full run showed

The first run with the real model (`gemini-3.5-flash-lite` behind the alias) matched 39 of my 40
expected answers. The API returned HTTP 503 several times and every request succeeded after a retry.

The one difference was claim 10: a "headset for online meetings" whose receipt shows a game
controller and a video game. The model noticed that the receipt does not fit the claim and marked the
game as personal, but not the controller, so the claim went to manual review instead of being
rejected. `audit.jsonl` made the cause visible at once. I changed two things: the prompt now says that
gaming accessories are personal even though they are electronics, and a rule now rejects a claim when
something else was bought than described and part of it is personal. The second change means the
decision no longer depends on the model judging every single item correctly.

The next full run matched all 40 answers. That run is the committed `results.csv`.

## Protecting against regressions (bonus)

`tests/expected.csv` holds the answer I expect for all 40 claims, set from the policy before the first run.
The pipeline never reads it. `python -m expense_pipeline.evaluate` lists every difference. For any
change to the prompt or model I would:

1. Run the unit tests. They cover the rules and error handling without AI.
2. Run the pipeline with `--no-cache` and evaluate it. New Flash-Lite models ignore the
   `temperature` setting, so answers can vary. I would do 3 to 5 runs and look for unstable claims.
3. Treat errors by cost. A wrong `APPROVED` loses money and should block the change. An unnecessary
   `MANUAL_REVIEW` only costs time, so a small number is acceptable.
4. Compare `audit.jsonl` before and after, to see which fact changed.
5. Add every mistake found by a reviewer to the labelled set. These 40 claims were visible while the
   prompt was written, so new, unseen documents are needed for an honest score.

In production I would run this in CI and pin an exact model version, because the `-latest` alias can
change without notice.

## What I would improve with more time

- Scanned documents and photos. They have no text layer and now go to manual review. Gemini can read
  images, so the PDF itself could be sent.
- Exchange rates for documents that are not in EUR.
- Memory across runs, to find a document that was already submitted last month.
- A simple screen for reviewers, with their decisions saved as new test cases.
- A second, independent model reading for expensive claims, with a review if the two disagree.
