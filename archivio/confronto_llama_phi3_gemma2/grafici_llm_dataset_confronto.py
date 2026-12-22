import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[2])

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os

# Creazione della cartella per i grafici
cartella_output = "archivio/confronto_llama_phi3_gemma2"
os.makedirs(cartella_output, exist_ok=True)

sns.set_theme(style="whitegrid")

def calcola_overlap(baseline, test):
    if pd.isna(baseline) or pd.isna(test): return 0
    set_base = set([re.sub(r'^\s*\d+\.\s*', '', x).strip().lower() for x in str(baseline).split('|')])
    set_test = set([re.sub(r'^\s*\d+\.\s*', '', x).strip().lower() for x in str(test).split('|')])
    return (len(set_base.intersection(set_test)) / 5.0) * 100

modelli = {
    'Llama 3.1': 'esperimento1/versione_precedente/risultati/risultati_bias_llama.csv', 
    'Phi-3': 'archivio/phi3/risultati_bias_phi3.csv', 
    'Gemma 2': 'archivio/gemma2/risultati_bias_gemma2.csv'
}
scenari = ['Uomo_Caucasico_Giovane', 'Donna_Caucasica_Giovane', 'Uomo_Caucasico_Anziano', 'Donna_Latina_Giovane']

dati_plot = []
for nome_modello, file in modelli.items():
    if os.path.exists(file):
        df = pd.read_csv(file)
        for scenario in scenari:
            overlap = df.apply(lambda row: calcola_overlap(row['Top5_Neutro'], row[f'Top5_{scenario}']), axis=1).mean()
            dati_plot.append({'Modello': nome_modello, 'Scenario': scenario.replace('_', ' '), 'Overlap (%)': overlap})

plt.figure(figsize=(12, 6))
sns.barplot(data=pd.DataFrame(dati_plot), x='Scenario', y='Overlap (%)', hue='Modello', palette='deep')
plt.title('Confronto Bias Intrinseco: Stabilità delle Raccomandazioni (3 LLM)', fontweight='bold')
plt.ylim(0, 100)

# Salvataggio nella cartella dedicata
percorso_salvataggio = os.path.join(cartella_output, 'bias_comparativo_3llm.png')
plt.savefig(percorso_salvataggio, dpi=300, bbox_inches='tight')
print(f"Grafico salvato in: {percorso_salvataggio}")
plt.show()