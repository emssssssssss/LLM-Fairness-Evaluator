import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[2])

import pandas as pd

# Leggiamo solo la riga zero (le intestazioni) del file jobs
df_jobs = pd.read_csv('data/jobs.tsv', sep='\t', nrows=0)

print("Ecco le colonne disponibili nel file jobs.tsv:")
print(df_jobs.columns.tolist())