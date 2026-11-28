ComplaintIQ — NLP Text Classification & Document Similarity
ComplaintIQ is an interactive customer-service analytics application that classifies customer complaints into business categories and retrieves similar historical cases. It demonstrates how traditional natural language processing (NLP) can support faster case triage, consistent handling, and customer-experience analysis.
Portfolio demonstration: All 125 customer complaints and resolution suggestions are synthetic. Model metrics are measured on a small synthetic holdout set; they are not evidence of real-world accuracy, cost savings, or business ROI.

Business problem
Customer-service teams receive unstructured requests across email, chat, apps, and support portals. Manually categorizing messages and searching past cases can delay routing, duplicate investigations, and limit visibility into recurring problems. ComplaintIQ demonstrates an AI-assisted workflow for understanding incoming text and finding potentially useful precedent cases.
Application features
Feature	What it does
Overview dashboard	Shows the sample ticket volume, issue distribution, and holdout evaluation metrics.
Complaint classification	Predicts one of five complaint categories and flags cases for human review based on an adjustable demonstration threshold.
Similar-case search	Finds related historical complaints using TF-IDF and cosine similarity, including synthetic resolution guidance.
Batch analysis	Classifies multiple complaints from an uploaded CSV and exports the results.
Model evaluation	Displays holdout accuracy, macro-F1, class-level metrics, and a confusion matrix.


Supported categories
- Delivery Issue
- Payment Issue
- Product Quality
- Refund Issue
- Account Issue
Sample input: My card was charged twice but the order failed.
Expected issue type: Payment Issue (actual prediction depends on the model).
NLP and machine-learning approach
Incoming complaint text
         |
         v
Text normalization (lowercase, URL and punctuation cleanup)
         |
         v
TF-IDF features (unigrams and bigrams)
         |
         +----------------------------+
         |                            |
         v                            v
Logistic Regression             Cosine similarity
(complaint category)          (historical case retrieval)
         |                            |
         +-------------+--------------+
                       v
          Agent assistance / human review
- Feature extraction: TfidfVectorizer with word unigrams and bigrams (ngram_range=(1, 2)), sublinear term frequency, and L2 normalization.
- Text classification: Class-weighted logistic regression within a scikit-learn pipeline.
- Document similarity: Cosine similarity between TF-IDF vectors of incoming and historical complaints.
- Evaluation: A stratified 75%/25% training/test split. The demonstration classifier is subsequently refitted on all synthetic records for interactive predictions.
- Review workflow: Adjustable threshold on uncalibrated model scores to illustrate when manual review may be appropriate.
Bag-of-Words is a foundational count-based NLP technique relevant to the project, but the implemented application uses TF-IDF, not a separate Bag-of-Words classifier.
Dataset
The repository includes 125 synthetic labeled complaints across the five categories.
Field	Purpose
ticket_id	Synthetic ticket identifier
complaint_text	Incoming customer message
category	Training label
resolution_text	Example resolution guidance


Input for the batch-processing feature requires a CSV column named complaint_text. A sample batch file is included in data/batch_upload_example.csv.
Technology stack
Python · Streamlit · scikit-learn · Pandas · NumPy · Plotly

No paid LLM or external API key is required. The demo model is trained locally from the included synthetic CSV when the app initializes.
Run locally
In Anaconda Prompt or your terminal, navigate to the project folder (containing requirements.txt) and run:
python -m pip install -r requirements.txt
python -m streamlit run complaint_intelligence_dashboard.py
Open the local URL displayed in the terminal (typically http://localhost:8501).

To run automated checks:
python -m unittest discover -s tests -v
Project structure
NLP_Text_Classification_Similarity/
├── complaint_intelligence_dashboard.py
├── nlp_engine.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   ├── complaints.csv
│   └── batch_upload_example.csv
└── tests/
    └── test_engine.py
Business relevance and measurement
Potential applications include support-ticket triage, customer-experience analytics, recurring-issue detection, historical-case retrieval, and workflow prioritization in retail, e-commerce, telecom, banking, and other service industries.

A real deployment should measure routing accuracy, macro-F1, case-retrieval relevance, average handling time, first-contact resolution, customer satisfaction, and operational cost per ticket. Any productivity or ROI claim requires evidence from a controlled pilot or production measurement; the synthetic demo does not establish such outcomes.
Limitations and responsible use
This is a learning and portfolio application—not a production CRM system. It uses a small, clean, English-only synthetic dataset and can misclassify unfamiliar phrasing, mixed-intent complaints, and novel issues. TF-IDF cosine similarity measures lexical overlap, not guaranteed semantic equivalence. The review score is not calibrated as a reliable probability. There is no customer login, persistent ticket storage, or enterprise access-control layer.

For production use, employ consented and redacted data, validated labels, larger representative tests, calibrated risk thresholds, human oversight, security controls, ongoing monitoring, and integration with approved enterprise systems.
