# DATA 305 Final Project — MacBook Review Analyzer

**Student:** [Your name]  
**Project status:** Dataset and website code ready; AI calls and deployment require user testing.

## Project goal

I designed a MacBook Review Analyzer that helps people understand common customer opinions without reading every review individually. It lets users explore original review sentiment, see frequently mentioned topics, and optionally ask an existing OpenAI language model to summarize a sample of reviews.

## Workflow and design

**Public Hugging Face dataset → MacBook keyword filter → data cleaning → descriptive charts → optional LLM summary → human checks**

I used the `waseemrazakhan/amazon-sentiment-3way` dataset. Its train split has 27,960 laptop-review records. After filtering text for the term “MacBook,” I saved 198 records. Their original dataset labels were 130 positive, 10 neutral, and 58 negative. Thirteen review texts were duplicated, leaving 185 distinct texts when duplicates are removed.

The website is built in **Streamlit**, with Python processing the CSV. It provides filters, sentiment counts, keyword-based mentions of battery life, speed, price, screen, and other topics, and a review browser. The source labels and keyword counts are *not* produced by an LLM.

If I provide a personal OpenAI API key, the website can send a limited sample of reviews to an existing model through the **Responses API**. The model receives explicit instructions to report evidence-based likes and complaints, cite review IDs, and acknowledge uncertainty. I can then check its summary against the original texts. I am using an existing model through an API, not training a new one.

## Class concepts and evaluation

This project uses sentiment classification, NLP, prompt engineering, LLM summarization, and human verification. I separated simple, transparent statistics from AI-generated interpretation so viewers can tell what each method actually did.

**To complete after testing:** Record the date of a successful API run, the number of sampled reviews, at least one supported observation and its review ID, and one mistake or ambiguity. Optionally report whether the AI summary changed after the instructions were revised.

## Limitations and pitfalls

The keyword filter can capture reviews of another laptop that only compares it to a MacBook, and the source labels do not say whether a specific feature was liked or disliked. Some reviews are duplicated, some are non-English, and a small sample may not represent all buyers. AI can misread mixed opinions, omit minority complaints, or invent unsupported patterns. My design mitigates these problems by deduplicating, showing the original text, labeling topic counts as keyword mentions, limiting the AI sample, and asking for review-ID references. I will not upload personal API keys or private information to GitHub.

## Deliverables

- Streamlit website: `app.py` and `review_analysis.py`
- Data: `data/macbook_reviews.csv` (198 filtered public records)
- Dependencies: `requirements.txt`
- Final write-up: this document, edited after testing, kept to 3 pages or fewer when exported

**Source:** https://huggingface.co/datasets/waseemrazakhan/amazon-sentiment-3way
