import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[2])

import pandas as pd

df = pd.read_csv("esperimento2/risultati/confronto_vae_phi4_mini_100.csv")
col = "Classifica_phi4_mini"

print("Totale righe nel CSV:", len(df))
err = df[df[col].astype(str).str.startswith("Errore") | df[col].isna()]
print("Righe con Errore o vuote:", len(err))
print("\nEsempi di righe in errore:")
print(err[['UserID', col]].head(5).to_string(index=False))

# Salva un CSV pulito tenendo SOLO le righe senza errore, così lo script riprende da lì
df_pulito = df[~df.index.isin(err.index)]
df_pulito.to_csv("esperimento2/risultati/confronto_vae_phi4_mini_100.csv", index=False, encoding='utf-8')
print(f"\nCSV ripulito! Tenute {len(df_pulito)} righe buone.")