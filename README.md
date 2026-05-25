# llm-fairness-evaluator

This repository contains the architecture and implementation for an **AI-driven HR Recommendation System based on VAErec**, enriched with probabilistic data imputation techniques and audited using **Large Language Models (LLMs)** for **algorithmic fairness**.

The core objective of this project is to identify, evaluate, and mitigate gender, racial, and age biases within deep-learning-based job recommendation pipelines.

---


## Dataset & External Sources
DATASET: Kaggle (2012). Job Recommendation Challenge. Datatset provided by CareerBuilder. Retrieved from: https://www.kaggle.com/competitions/job-recommendation
To simulate a production-ready environment with sensitive attributes, this project combines real-world user interaction data with historical US government benchmarks:

1. **User Interaction Data (CareerBuilder Challenge)**:
   * Since the official Kaggle challenge is closed and the original files are no longer directly accessible on the platform, the raw data was retrieved from verified historical backups of the competition. The source includes user click-stream history (`apps.tsv`), user profiles (`users.tsv`), employment history (`user_history.tsv`), and job metadata (`jobs.tsv`).
2. **Government Demographic Benchmarks (USA, 2012)**:
   * To inject realistic demographic distributions, the pipeline web-scrapes data directly from the United States government archives to match the dataset's chronological context (2012).
   * **Official Source**: [US Bureau of Labor Statistics (BLS) - Table 11 (2012)](https://www.bls.gov/cps/aa2012/cpsaat11.htm) (*Employed persons by detailed occupation, sex, race, and Hispanic or Latino ethnicity*).

---

## Prerequisites & Installation

To run the pipeline locally or within a Jupyter Notebook environment, you need Python 3.8+ and the following specific libraries. 

### 1. Fast Installation via Terminal
Run the following command in your terminal or prompt to install all required dependencies, including the parsing engine:

```bash
pip install pandas requests lxml numpy
