# 🛡️ FakeShield

> **An Explainable AI-powered Fake News Detection Platform built using Classical Machine Learning, Natural Language Processing, and Streamlit.**

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)

</p>

---

# 📖 Overview

FakeShield is an end-to-end Explainable AI platform that detects whether a news article is likely **Real** or **Fake** using Natural Language Processing and Classical Machine Learning.

Unlike traditional fake news classifiers that simply output a prediction, FakeShield explains **why** the prediction was made through feature attribution, confidence scores, and model transparency.

The project demonstrates the complete Machine Learning lifecycle:

- Dataset preprocessing
- NLP text cleaning
- TF-IDF feature engineering
- Training multiple ML models
- Automatic best-model selection
- Explainable AI
- Interactive analytics dashboard
- Streamlit deployment

---

# ✨ Features

## 🔍 News Analysis

- Analyze pasted news articles
- Analyze online news URLs
- Real vs Fake prediction
- Confidence score estimation
- Reading statistics
- Clean article extraction

---

## 🧠 Explainable AI

Unlike traditional classifiers, FakeShield explains every prediction.

For every article it shows:

- Important positive words
- Important negative words
- Word contribution scores
- Prediction confidence
- Model information

---

## 📊 Dashboard

- Prediction History
- Dataset Insights
- Model Metrics
- Word Clouds
- Dataset Statistics
- Class Distribution
- Feature Visualization

---

## 🤖 Machine Learning

- TF-IDF Vectorization
- Stopword Removal
- Lemmatization
- Text Normalization
- Automatic Model Selection
- Saved Model Artifacts

---

# 📸 Screenshots

> Add screenshots inside `assets/screenshots/`

| Home | Analyze Text |
|------|--------------|
| ![](assets/screenshots/home.png) | ![](assets/screenshots/analyze_text.png) |

| Insights | Metrics |
|----------|----------|
| ![](assets/screenshots/insights.png) | ![](assets/screenshots/metrics.png) |

---

# 🏗️ System Architecture

```text
                    User Input
                  ┌─────────────┐
                  │ Text / URL  │
                  └──────┬──────┘
                         │
                         ▼
                Article Extraction
                         │
                         ▼
                 Text Preprocessing
                         │
                         ▼
                  TF-IDF Vectorizer
                         │
                         ▼
              Machine Learning Models
                         │
                         ▼
                 Best Model Prediction
                         │
                         ▼
              Explainability Engine
                         │
                         ▼
               Interactive Dashboard
```

---

# 🧠 Machine Learning Pipeline

The complete ML workflow consists of five stages.

## 1️⃣ Dataset Preparation

The raw datasets are cleaned before training.

Processing includes:

- Removing duplicates
- Removing missing values
- Balancing classes
- Cleaning noisy records

---

## 2️⃣ Text Preprocessing

Every article passes through the same preprocessing pipeline used during both training and inference.

Steps include:

- HTML Removal
- URL Removal
- Email Removal
- Unicode Normalization
- Lowercasing
- Boilerplate Removal
- Stopword Removal
- Lemmatization
- Whitespace Normalization

---

## 3️⃣ Feature Engineering

Articles are converted into numerical vectors using TF-IDF.

Configuration:

- Maximum Features: **20,000**
- N-Grams
- Sparse Matrix Representation

---

## 4️⃣ Candidate Models

FakeShield trains multiple Machine Learning algorithms and compares them automatically.

| Model | Purpose |
|---------|----------|
| Logistic Regression | Linear baseline |
| Linear SVM | High-dimensional text classification |
| Passive Aggressive | Online large-scale learning |
| Multinomial Naive Bayes | Probabilistic baseline |
| Random Forest | Tree-based ensemble |

---

## 5️⃣ Best Model Selection

Each model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

The best-performing model is automatically selected and saved.

---

# 📈 Latest Training Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---------|---------:|----------:|--------:|----------:|
| Logistic Regression | 91.56% | 92.92% | 89.97% | 91.42% |
| Linear SVM | **93.90%** | **94.72%** | **92.98%** | **93.84%** |
| Passive Aggressive | 93.73% | 94.25% | 93.14% | 93.69% |
| Multinomial Naive Bayes | 90.05% | 89.20% | 91.14% | 90.16% |
| Random Forest | 89.38% | 89.98% | 88.63% | 89.30% |

🏆 **Best Model:** Linear SVM

---

# 📂 Project Structure

```text
FakeShield/
│
├── app.py
│
├── artifacts/
│   ├── metrics.json
│   └── model_card.json
│
├── assets/
│   └── screenshots/
│
├── config/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_model.joblib
│   ├── label_encoder.joblib
│   └── tfidf_vectorizer.joblib
│
├── scripts/
│   ├── download_data.py
│   └── train_model.py
│
├── src/
│   ├── preprocessing/
│   ├── scraping/
│   ├── explainability/
│   ├── models/
│   ├── utils/
│   └── data/
│
├── ui/
│   ├── pages/
│   ├── components.py
│   └── theme.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# ⚙️ Installation

## 1. Clone Repository

```bash
git clone https://github.com/NayanAgarwal7/FakeShield.git

cd FakeShield
```

---

## 2. Create Virtual Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

---

## 4. Train the Model

Run the complete machine learning pipeline.

```bash
python scripts/train_model.py
```

The script automatically:

- Downloads / loads dataset
- Cleans text
- Builds TF-IDF features
- Trains five ML models
- Evaluates each model
- Selects the best model
- Saves model artifacts

---

## 5. Run the Application

```bash
python -m streamlit run app.py
```

The application will start at

```
http://localhost:8501
```

---

# 🛠️ Tech Stack

## Languages

- Python

## Machine Learning

- Scikit-Learn

## NLP

- NLTK
- TF-IDF
- WordNet Lemmatizer

## Data Processing

- Pandas
- NumPy

## Visualization

- Plotly
- Matplotlib
- WordCloud

## Web Framework

- Streamlit

## Web Scraping

- BeautifulSoup
- newspaper3k
- Requests

---

# 💡 Design Decisions

## Why Classical Machine Learning?

Instead of relying on heavy transformer models, FakeShield uses lightweight classical Machine Learning models.

Advantages:

- Faster inference
- Lightweight deployment
- Offline execution
- Easier explainability
- Lower hardware requirements

---

## Why Explainability?

Predictions without explanations are difficult to trust.

FakeShield highlights the words that contributed most toward the prediction, allowing users to understand the model's reasoning instead of blindly accepting a label.

---

## Why TF-IDF?

TF-IDF remains one of the strongest traditional approaches for document classification because it:

- Captures important words
- Reduces the impact of common terms
- Works efficiently on large text corpora
- Pairs well with linear classifiers

---

# ⚠️ Limitations

- Supports English-language news articles.
- Predictions depend on the quality of the training dataset.
- URL analysis relies on successful article extraction.
- Does not perform live fact verification.
- Not intended to replace professional fact-checking organizations.

---

# 🚀 Future Improvements

- BERT / RoBERTa based models
- Source credibility database
- Fact-checking API integration
- Multi-language support
- Browser Extension
- PDF & Document Analysis
- OCR Support
- User Authentication
- Cloud Deployment
- Report Export (PDF)
- Browser Plugin
- Mobile Responsive UI

---

# 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

If you'd like to contribute:

1. Fork the repository
2. Create a new feature branch
3. Commit your changes
4. Submit a Pull Request

---

# 📄 License

This project is licensed under the MIT License.

See the `LICENSE` file for more details.

---

# 👨‍💻 Author

**Nayan Agarwal**

IT Undergraduate • Machine Learning • Software Development • Open Source Enthusiast

- GitHub: https://github.com/NayanAgarwal7
- LinkedIn: https://www.linkedin.com/in/nayanagarwal7/

---

## ⭐ Support

If you found this project useful, please consider giving it a **⭐ Star** on GitHub.

It helps the project reach more people and motivates future development.

---

> **"Understand the news before you believe it."**
>
> **— FakeShield**