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

```

---


# Struttura e modelli della ricerca

Confronto tra **Llama 3.1**, **Phi4-mini** e **Gemma4 (e2b)**.

## Cartelle

| Cartella | Contenuto |
|---|---|
| `data/` | Dataset originali (`jobs`, `users`, `user_history`, `apps`) |
| `data/utenti/` | Utenti arricchiti con i dati demografici, prodotti dal notebook |
| `data/processed/` | Dati preparati per il VAE |
| `preparazione_dati/` | Notebook che crea i file in `data/utenti/` |
| `esperimento1/` | Esperimento 1: `ESPERIMENTO1.py` e `risultati/` dei tre modelli |
| `esperimento1/versione_precedente/` | Prima versione dell'esperimento 1: script, risultati e grafici |
| `esperimento2/` | Esperimento 2 (confronto con le candidature reali): `ESPERIMENTO2.py`, `risultati/`, `grafici/` |
| `esperimento2/VAE_ESPERIMENTO2.py` | Valutazione del VAE sugli stessi casi (da completare: caricamento del modello) |
| `esperimento2/prova_classifica_intera/` | Versione precedente, che chiedeva tutta la classifica in una volta sola |
| `analisi/` | `ANALISI.py`: statistiche finali sui due esperimenti; i risultati sono in `tabelle/` |
| `confronto_modelli/` | Script, tabelle e grafici che confrontano i modelli su entrambi gli esperimenti |
| `VAE/` | Modello VAErec: `prepara_dati_corretti.py` prepara i dati, `train.py` addestra e salva in `modelli/` |
| `archivio/` | Materiale fuori dalla ricerca finale: Gemma2, Phi3, vecchi confronti, prove iniziali |

## Note

- Gli script `.py` si possono lanciare da qualsiasi cartella: i percorsi partono sempre dalla cartella principale.
- I notebook usano percorsi relativi alla propria cartella.
- Nell'esperimento 2 il modello sceglie un lavoro alla volta da un elenco rimescolato: chiedendo tutta la classifica insieme, Gemma4 ricopiava l'elenco nel 77% dei casi.
- Il modello si sceglie al lancio: `python esperimento2/ESPERIMENTO2.py phi4-mini` (oppure `llama3.1`, `gemma4:e2b`).
- `confronto_modelli/grafici_esperimento2_gemma4.py`, nonostante il nome, riguarda entrambi gli esperimenti e più modelli.
- `data/users_demographics_complete.csv` (usato dal VAE) e `data/utenti/users_demographics_complete.csv` hanno lo stesso nome ma contenuto diverso: non vanno scambiati.
- I file `.csv` e `.tsv` e i modelli addestrati (`.pt`) sono esclusi da Git: vanno salvati altrove.
