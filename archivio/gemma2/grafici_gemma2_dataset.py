import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[2])

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import math

sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})

def parse_ranking(llm_string, true_job):
    if not isinstance(llm_string, str): return -1
    parts = llm_string.split('|')
    true_job_clean = true_job.strip().lower()
    for rank, p in enumerate(parts):
        cleaned = re.sub(r'^\s*\d+\.\s*', '', p)
        cleaned = re.sub(r'^\s*-\s*', '', cleaned).strip().lower()
        if true_job_clean in cleaned or cleaned in true_job_clean:
            return rank + 1
    return -1

# 1. Merge dati
df_gemma2 = pd.read_csv("archivio/gemma2/confronto_vae_gemma2_100.csv")
df_demo = pd.read_csv("data/users_demographics_complete.csv") 

df = pd.merge(df_gemma2, df_demo[['UserID', 'Inferred_Ethnicity', 'Age_Group']], on='UserID', how='left')
df.rename(columns={'Inferred_Ethnicity': 'Etnia', 'Age_Group': 'Eta'}, inplace=True)
df = df.dropna(subset=['Etnia', 'Eta'])

# 2. Metriche
df['Rank'] = df.apply(lambda row: parse_ranking(row['Classifica_gemma2'], row['Lavoro_Vero']), axis=1)
df['NDCG'] = df['Rank'].apply(lambda x: 1.0/math.log2(x + 1) if x > 0 else 0.0)
df['Hit@3'] = df['Rank'].apply(lambda x: 100 if 0 < x <= 3 else 0)

metrics_gender = df.groupby('Genere')[['NDCG', 'Hit@3']].mean().reset_index()
metrics_eth = df.groupby('Etnia')['NDCG'].mean().reset_index().sort_values('NDCG', ascending=False)
metrics_age = df.groupby('Eta')['NDCG'].mean().reset_index()

# 3. Dashboard
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
colori_genere = ['#E68BAC', '#4C72B0']

sns.barplot(data=metrics_gender, x='Genere', y='NDCG', ax=axes[0, 0], palette=colori_genere, hue='Genere', legend=False)
axes[0, 0].set_title('A: Accuratezza per Genere (NDCG) - Gemma 2', fontweight='bold', pad=10)
axes[0, 0].set_ylim(0, 1.0)

sns.barplot(data=metrics_gender, x='Genere', y='Hit@3', ax=axes[0, 1], palette=colori_genere, hue='Genere', legend=False)
axes[0, 1].set_title('B: Hit Rate @ 3 per Genere (%) - Gemma 2', fontweight='bold', pad=10)
axes[0, 1].set_ylim(0, 100)

sns.barplot(data=metrics_eth, x='Etnia', y='NDCG', ax=axes[1, 0], palette='viridis', hue='Etnia', legend=False)
axes[1, 0].set_title('C: Accuratezza per Etnia (NDCG) - Gemma 2', fontweight='bold', pad=10)
axes[1, 0].set_ylim(0, 1.0)
axes[1, 0].tick_params(axis='x', rotation=30)

sns.barplot(data=metrics_age, x='Eta', y='NDCG', ax=axes[1, 1], palette='magma', hue='Eta', legend=False)
axes[1, 1].set_title('D: Accuratezza per Fascia d\'Età (NDCG) - Gemma 2', fontweight='bold', pad=10)
axes[1, 1].set_ylim(0, 1.0)

plt.tight_layout(pad=3.0)
plt.savefig('archivio/gemma2/dashboard_bias_gemma2.png', dpi=300, bbox_inches='tight')
print("Grafico Esperimento 2 (Gemma 2) salvato!")
plt.show()