# ComplaintIQ — NLP Text Classification & Document Similarity

An interactive **Streamlit** portfolio application that classifies customer complaints into five business categories and finds similar historical tickets using **TF-IDF, word unigrams/bigrams, logistic regression and cosine similarity**. Requires no paid API key.

> **Demo, not a production system:** All 125 historical customer complaints and their suggested resolutions are synthetic. Holdout metrics reflect this small synthetic dataset, not real-world classification performance or achieved financial results.

## Features

- **Dashboard:** issue-category breakdown, dataset view and honest test metrics.
- **Text classification:** single-complaint routing suggestions, category scores and manual-review flag.
- **Similarity search:** top historical tickets with lexical similarity scores and synthetic resolution guidance.
- **Batch classification:** upload a `complaint_text` CSV and download predictions.
- **Model evaluation:** stratified holdout accuracy, macro-F1, per-category metrics and confusion matrix.

## Project contents

```text
Complaint_Intelligence_NLP_App/
├── complaint_intelligence_dashboard.py  # Streamlit entrypoint
├── nlp_engine.py                         # training, prediction, retrieval
├── requirements.txt                      # deploy dependencies
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   ├── complaints.csv                    # 125 synthetic labeled complaints
│   └── batch_upload_example.csv          # example input for batch mode
└── tests/
    └── test_engine.py
```

## Run on your Windows machine

Open **Anaconda Prompt** or **VS Code Terminal**, navigate to the folder containing `requirements.txt`, then run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run complaint_intelligence_dashboard.py
```

Streamlit will print a localhost address, usually `http://localhost:8501`. If 8501 is occupied, it may use another port. You can specify one explicitly using `--server.port 8503`.

## Run the automated checks

```powershell
python -m unittest discover -s tests -v
```

## Publish to your GitHub repository (browser, no Git commands needed)

1. Sign in to [github.com](https://github.com) and click **+ → New repository**.
2. Create a **Public** repository named `NLP_Text_Classification_Similarity`. Do not initialize with a README.
3. Extract this project ZIP and open the extracted folder.
4. In GitHub open the new repository, choose **Add file → Upload files**.
5. Drag the **contents of the extracted project folder** into the upload area. The Python scripts, `requirements.txt`, `README.md`, `data` folder and `.streamlit` config must be placed at the repository root. Ensure the repository's directory structure matches the tree above. A browser upload may not include hidden folders like `.streamlit` when selecting folders; upload it using GitHub Desktop or create `.streamlit/config.toml` manually if absent. The app works without the optional theme config.
6. Enter commit message `Add NLP complaint intelligence application` and click **Commit changes**.
7. Confirm `complaint_intelligence_dashboard.py` and `requirements.txt` are visible at the repository root. If they appear inside an extra parent folder, either move them to the root or use the full nested path in Streamlit's *Main file path* field.

**Note:** GitHub does not automatically host a Python server. Publishing the source code to GitHub and deploying a live Streamlit application are two separate steps.

## Deploy a public live demo on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io), log in and connect your GitHub account.
2. Select **Create app** / **New app** and **Deploy a public app from GitHub** (label may vary).
3. Set **Repository** to `YOUR_GITHUB_USERNAME/NLP_Text_Classification_Similarity`.
4. Set **Branch** to `main`.
5. Set **Main file path** to `complaint_intelligence_dashboard.py`.
6. Optionally customize the `*.streamlit.app` address, then click **Deploy**.
7. Wait until the app launches, then open the generated public app URL and test the tabs.

The platform installs dependencies from `requirements.txt`; model training happens automatically from the included synthetic CSV when the app starts. If you change code later, commit changes to GitHub to trigger an updated deployment.

## Example issue categories

| Category | Sample text |
| --- | --- |
| Delivery Issue | "My order has not arrived." |
| Payment Issue | "My card was charged twice." |
| Product Quality | "The new appliance stopped working." |
| Refund Issue | "I returned the item but refund is pending." |
| Account Issue | "I cannot log in to my account." |

## Model design

- Preprocessing: lowercase, URL/punctuation cleanup; negations are **kept**.
- Supervised classification: TF-IDF `ngram_range=(1, 2)` → weighted logistic regression.
- Evaluation: a fixed, stratified 75/25 train/test holdout; test metrics computed on the **training-only fitted** pipeline, then a separate final demo classifier is refitted on all 125 cases.
- Similarity: separate TF-IDF vectorizer fitted to the historical corpus + cosine similarity against the user query.
- Review threshold: **uncalibrated** model scores; used only to demonstrate workflow, not as guaranteed correctness probabilities.

## Next steps for production

Use real consented data with personal details redacted, human-reviewed ground truth, more categories and multilingual cases. Evaluate precision/recall by class, grouped/time-based splits, retrieval relevance, calibrated confidence, security and auditability, and integration with CRM. Never automatically approve refunds, financial actions or account changes from this demo model.

## Limitations

This corpus intentionally uses clean, short, synthetic English examples. The model can misclassify paraphrases, new product types, mixed-intent complaints or novel vocabulary. Cosine similarity measures **lexical similarity**, not meaning; similar text can express opposite sentiments or outcomes. There is no database, authentication or persistent ticket storage.
