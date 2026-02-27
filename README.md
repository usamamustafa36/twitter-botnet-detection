<div align="center">

# Social Media Botnet Detection

**Multi-modal deep learning framework for detecting coordinated inauthentic behavior and botnet activity on Twitter/X**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Domain](https://img.shields.io/badge/Domain-Social%20Media%20Security%20%7C%20Botnet%20Detection-red)]()

</div>

---

## Overview

This project implements a **multi-modal machine learning pipeline** for detecting botnet accounts and coordinated inauthentic behavior on Twitter/X. The system analyzes behavioral patterns, network topology, and content features to identify automated accounts with high accuracy.

Social media botnets pose significant threats to information integrity, democratic processes, and public discourse. This framework provides researchers and platform security teams with reproducible tools for botnet campaign detection.

---

## Detection Methodology

The system combines four complementary detection signals:

```
┌────────────────────────────────────────────────────────────┐
│             Multi-Modal Botnet Detection Pipeline           │
│                                                             │
│  Account Metadata  ──▶  Feature Engineering                │
│  Behavioral Data   ──▶  ┌─────────────────────┐            │
│  Content Analysis  ──▶  │  Ensemble Classifier │──▶ Score  │
│  Network Graph     ──▶  └─────────────────────┘            │
│                                                             │
│  Explainability: SHAP + LIME feature importance            │
└────────────────────────────────────────────────────────────┘
```

### Feature Categories

| Category | Features |
|---|---|
| **Account metadata** | Account age, verification status, follower/following ratio, profile completeness |
| **Behavioral patterns** | Posting frequency, time-of-day distribution, reply vs. original ratio, retweet ratio |
| **Content analysis** | Lexical diversity, hashtag density, URL ratio, sentiment consistency |
| **Network topology** | Follower graph clustering coefficient, coordinated action detection |

---

## Models Implemented

| Model | Approach | Use Case |
|---|---|---|
| **Random Forest** | Ensemble, feature importance | Interpretable baseline |
| **Gradient Boosting (XGBoost)** | Boosting | High accuracy |
| **CNN + LSTM** | Deep learning, sequential behavior | Temporal pattern detection |
| **Graph Neural Network** | Network topology | Coordinated network detection |
| **Ensemble Voting** | Combined predictions | Production-ready |

---

## Key Results

- Detection accuracy: **>95%** on standard botnet benchmark datasets
- False positive rate: **<2%** (minimizing impact on legitimate users)
- SHAP explainability: identifies top discriminating features per account
- Real-time inference: **<50ms** per account classification

---

## Installation & Usage

```bash
git clone https://github.com/usamamustafa36/twitter-botnet-detection.git
cd twitter-botnet-detection

pip install -r requirements.txt

# Run the unified detection pipeline
python3 unified_botnet_detection_fixed.py
```

---

## Project Structure

```
twitter-botnet-detection/
├── unified_botnet_detection_fixed.py    # Main detection pipeline
├── requirements.txt
├── README.md
└── botnet_detection_results/            # Generated evaluation outputs
    ├── confusion_matrices/
    ├── roc_curves/
    ├── shap_explanations/
    └── metrics_report.json
```

---

## Technical Stack

| Component | Technology |
|---|---|
| Deep Learning | TensorFlow / Keras |
| ML Models | Scikit-learn, XGBoost |
| Explainability | SHAP, LIME |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |

---

## Research Context

Botnet detection on social media is an active research problem with implications for:

- **Platform integrity** — identifying and removing inauthentic accounts
- **Election security** — detecting coordinated influence operations
- **Brand protection** — identifying fake engagement campaigns
- **Misinformation spread** — tracing amplification networks

**Related datasets:**
- Cresci-2017 botnet dataset
- TwiBot-20 / TwiBot-22
- CAVERLEE-2011 social honeypot

---

## Ethical Considerations

This tool is designed for **research and platform safety** use cases only. Botnet detection models can produce false positives; any enforcement action should involve human review. Do not use to target or suppress legitimate users.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

