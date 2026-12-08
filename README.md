# MacBook Review Analyzer

A DATA 305 final-project website built with **Python + Streamlit** using a public customer-review dataset. The default CSV includes **198 reviews containing the word MacBook**. It uses the dataset's original sentiment labels and counts rule-based topic mentions. With a user-provided OpenAI API key, it can also generate a **real AI-written summary** of a selected review sample.

## Files

- `app.py` — website
- `review_analysis.py` — transparent analysis rules and sample-selection functions
- `data/macbook_reviews.csv` — 198-row input CSV from Hugging Face
- `requirements.txt` — Python dependencies for deployment
- `.streamlit/config.toml` — optional website style settings
- `REPORT_DRAFT.md` — draft project write-up you can edit for the professor
- `tests/` — basic tests for data processing

## Run locally

1. Open Terminal in this folder.
2. Run `pip install -r requirements.txt`.
3. Run `streamlit run app.py`.
4. Open the local website URL displayed by Streamlit.

The website works **without an API key** for the original labels, topic-mention charts, search, and review browsing. For an **AI-generated** summary, enter your own OpenAI API key into the website's password field and click **Analyze reviews with AI**. This makes an API call and may incur costs; the key is not stored in the project.

## Publish as a website (Streamlit Community Cloud)

1. Create a GitHub repository and upload the project files, keeping the `data/` and `.streamlit/` folders. Do **not** upload an API key.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Choose **Create app**, select your repository, and enter `app.py` as the main file.
4. Deploy. The hosted site works for dataset exploration without a key. For AI summaries, you can enter a key on the page during a private demonstration.

**Warning:** Do not place your API key into a public GitHub repository or share screenshots showing your key. If you make the website public, visitors who want AI analysis must supply their own key. The app does not have a publicly funded shared AI endpoint.

## Project method

1. Source: https://huggingface.co/datasets/waseemrazakhan/amazon-sentiment-3way (`train` split, 27,960 laptop reviews).
2. Extract reviews mentioning “MacBook” using a case-insensitive keyword regex. Saved output: 198 rows, with 130 positive, 10 neutral, 58 negative overall labels. A keyword match does not prove that the product under review is a MacBook.
3. Remove repeated texts by default, leaving **185 unique texts**.
4. Show source overall sentiment, category keyword mentions, and review search/filter tools.
5. Optional: send up to 30 sampled reviews to an OpenAI model through the Responses API for a grounded summary with review-ID references.
6. Verify AI claims by reading the referenced original review text.

## Limitations

- Topic charts are keyword **mentions**, not aspect-level sentiment classification.
- Original overall sentiment labels may be wrong or too coarse for mixed reviews.
- Some reviews mention MacBook only as a comparison, and some repeat. The optional stricter filter checks only the first 300 characters.
- Sampled AI output is **not** based on every source review; it may miss themes.
- AI summaries can hallucinate or misunderstand sarcasm or non-English reviews. Validate claims manually.
- No model was trained from scratch. This app uses an existing model via API when available.

## Evaluation idea

Manually inspect 15 randomly selected reviews. For each, identify the actual product, sentiment, and aspects, then compare those findings against the source label and AI summary. Record false positives and unsupported summary claims. If using AI, test two slightly different prompts on the same sample and compare consistency.
