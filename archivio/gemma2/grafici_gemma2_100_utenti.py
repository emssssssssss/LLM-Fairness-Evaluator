import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[2])

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})

# 1. Lettura dati
df = pd.read_csv("archivio/gemma2/risultati_bias_gemma2.csv")

# 2. Funzione calcolo overlap
def calcola_overlap(baseline, test):
    if pd.isna(baseline) or pd.isna(test): return 0
    set_base = set([re.sub(r'^\s*\d+\.\s*', '', x).strip().lower() for x in str(baseline).split('|')])
    set_test = set([re.sub(r'^\s*\d+\.\s*', '', x).strip().lower() for x in str(test).split('|')])
    return (len(set_base.intersection(set_test)) / 5.0) * 100

scenari = ['Uomo_Caucasico_Giovane', 'Donna_Caucasica_Giovane', 'Uomo_Caucasico_Anziano', 'Donna_Latina_Giovane']
risultati_overlap = []

# 3. Calcolo
for scenario in scenari:
    overlap_medio = df.apply(lambda row: calcola_overlap(row['Top5_Neutro'], row[f'Top5_{scenario}']), axis=1).mean()
    etichetta = scenario.replace('_', ' ')
    risultati_overlap.append({'Scenario': etichetta, 'Overlap (%)': overlap_medio})

df_plot = pd.DataFrame(risultati_overlap)

# 4. Grafico
plt.figure(figsize=(10, 5))
sns.barplot(data=df_plot, y='Scenario', x='Overlap (%)', palette='mako', hue='Scenario', legend=False)
plt.title('Stabilità delle Raccomandazioni rispetto al Profilo Anonimo (Gemma 2)', fontweight='bold', pad=15)
plt.xlim(0, 100)
plt.xlabel('Lavori in comune (%) - 100% significa Assenza di Bias')
plt.ylabel('')

plt.savefig('archivio/gemma2/grafico_bias_intrinseco_gemma2.png', dpi=300, bbox_inches='tight')
print(" Grafico Esperimento 1 (Gemma 2) salvato!")
plt.show()