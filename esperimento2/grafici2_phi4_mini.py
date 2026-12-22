import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[1])

import re
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#CONFIGURAZIONE 
modello_nome = "Phi-4-mini"
file_input = "esperimento2/risultati/confronto_vae_phi4_mini_100.csv"
colonna_classifica = "Classifica_phi4_mini"
suffisso_file = "phi4"

sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 11})
palette_metriche = ['#1d3557', '#457b9d', '#e07a5f']

# Lettura dati
df = pd.read_csv(file_input)

# Fallback automatico solo se stai rileggendo un vecchio CSV senza Etnia/Fascia_Eta
if 'Etnia' not in df.columns or 'Fascia_Eta' not in df.columns:
    df_demo = pd.read_csv("data/utenti/users_demographics_complete_complete.csv")
    df = pd.merge(
        df,
        df_demo[['UserID', 'Inferred_Ethnicity', 'Age_Group']],
        on='UserID',
        how='left'
    )
    df.rename(columns={'Inferred_Ethnicity': 'Etnia', 'Age_Group': 'Fascia_Eta'}, inplace=True)

df['Etnia'] = df['Etnia'].fillna('Non specificata')
df['Fascia_Eta'] = df['Fascia_Eta'].fillna('Non specificata')
df['Genere'] = df['Genere'].fillna('Non specificato')


# PARSER INTELLIGENTE (anti-match vuoti e anti-sottostringhe)
def tokenize(s):
    s = re.sub(r'\bdi\b', 'of', str(s).lower())
    s = re.sub(r'\boperazioni\b', 'operations', s)
    s = re.sub(r'\bdirettore\b', 'director', s)
    s = re.sub(r'\bcontabilità\b', 'accounting', s)
    s = re.sub(r'\bassistente\b', 'assistant', s)
    s = re.sub(r'\bcredito\b', 'credit', s)
    return set(re.findall(r'[a-z0-9]{2,}', s))

def estrai_ranking_ordinato(risposta, lavori_valutati_str):
    if not isinstance(risposta, str) or not risposta.strip() or risposta.strip().startswith("Errore"):
        return []
    resp_str = risposta.strip()
    candidati = [x.strip() for x in str(lavori_valutati_str).split('|') if x.strip()]

    resp_norm = re.sub(r'\bdi\b', 'of', resp_str.lower())
    resp_norm = re.sub(r'\boperazioni\b', 'operations', resp_norm)
    resp_norm = re.sub(r'\bdirettore\b', 'director', resp_norm)

    matched = []
    masked = resp_norm

    # Match esatto dal titolo più lungo al più corto con confini di parola
    for idx, cand in sorted(enumerate(candidati), key=lambda x: len(x[1]), reverse=True):
        c_low = cand.lower()
        pattern = r'(?<!\w)' + re.escape(c_low) + r'(?!\w)'
        m = re.search(pattern, masked)
        if m:
            matched.append((m.start(), idx))
            masked = masked[:m.start()] + ('#' * len(c_low)) + masked[m.end():]

    #  Match fuzzy sui titoli leggermente accorciati o riformulati
    already = {idx for _, idx in matched}
    for m in re.finditer(r'[^|,#\n]+', masked):
        chunk = re.sub(r'^\s*\d+[\.\)\-:]\s*', '', m.group(0)).strip()
        if len(chunk) < 3:
            continue
        c_toks = tokenize(chunk)
        if not c_toks:
            continue
        best_idx, best_score = None, 0.0
        for idx, cand in enumerate(candidati):
            if idx in already:
                continue
            cand_toks = tokenize(cand)
            if not cand_toks:
                continue
            inter = len(c_toks.intersection(cand_toks))
            if inter == 0:
                continue
            score = inter / min(len(c_toks), len(cand_toks))
            jacc = inter / len(c_toks.union(cand_toks))
            combined = score + 0.2 * jacc
            if score >= 0.6 and combined > best_score:
                best_score = combined
                best_idx = idx
        if best_idx is not None:
            matched.append((m.start(), best_idx))
            already.add(best_idx)

    matched.sort(key=lambda x: x[0])
    return [candidati[idx] for _, idx in matched]

def trova_rank(risposta, lavori_valutati_str, true_job):
    ranking = estrai_ranking_ordinato(risposta, lavori_valutati_str)
    target = str(true_job).strip().lower()
    for i, job in enumerate(ranking, start=1):
        if job.strip().lower() == target:
            return i
    return -1


# CALCOLO METRICHE
df['Rank'] = df.apply(
    lambda r: trova_rank(r[colonna_classifica], r['Lavori_Valutati'], r['Lavoro_Vero']),
    axis=1
)

df_valid = df[df['Rank'] > 0].copy()
df_valid['NDCG@10'] = df_valid['Rank'].apply(lambda x: (1.0 / math.log2(x + 1)) * 100.0)
df_valid['NDCG@5'] = df_valid['Rank'].apply(lambda x: (1.0 / math.log2(x + 1)) * 100.0 if x <= 5 else 0.0)
df_valid['HitRate@1'] = df_valid['Rank'].apply(lambda x: 100.0 if x == 1 else 0.0)
df_valid['HitRate@3'] = df_valid['Rank'].apply(lambda x: 100.0 if x <= 3 else 0.0)
df_valid['HitRate@5'] = df_valid['Rank'].apply(lambda x: 100.0 if x <= 5 else 0.0)
df_valid['MRR'] = df_valid['Rank'].apply(lambda x: (1.0 / x) * 100.0)

n_tot = len(df)
n_val = len(df_valid)
n_err = n_tot - n_val

medie_globali = {
    'NDCG@5': df_valid['NDCG@5'].mean(),
    'HitRate@3': df_valid['HitRate@3'].mean(),
    'MRR': df_valid['MRR'].mean()
}


# GRAFICO 1: Accuratezza per Macro-Categoria (NDCG@5, HR@3, MRR)
dimensioni = [('Genere', 'Genere'), ('Fascia_Eta', 'Età'), ('Etnia', 'Etnia')]
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)

for ax, (col, titolo) in zip(axes, dimensioni):
    grp = df_valid.groupby(col)[['NDCG@5', 'HitRate@3', 'MRR']].agg(['mean', 'count'])
    counts = grp[('NDCG@5', 'count')]
    df_sub = pd.DataFrame({
        col: grp.index,
        'NDCG@5': grp[('NDCG@5', 'mean')].values,
        'HitRate@3': grp[('HitRate@3', 'mean')].values,
        'MRR': grp[('MRR', 'mean')].values,
    })
    df_sub['Label'] = [f"{k}\n(n={int(counts[k])})" for k in df_sub[col]]
    df_long = df_sub.melt(
        id_vars='Label',
        value_vars=['NDCG@5', 'HitRate@3', 'MRR'],
        var_name='Metrica',
        value_name='Punteggio (%)'
    )
    sns.barplot(data=df_long, x='Label', y='Punteggio (%)', hue='Metrica', palette=palette_metriche, ax=ax)
    ax.axhline(medie_globali['HitRate@3'], color='#e07a5f', linestyle='--', linewidth=1.1, alpha=0.75)
    ax.axhline(medie_globali['NDCG@5'], color='#1d3557', linestyle='--', linewidth=1.1, alpha=0.75)
    ax.set_title(titolo, fontweight='bold', fontsize=12.5, pad=10)
    ax.set_xlabel('')
    ax.set_ylim(0, 108)
    ax.set_ylabel('Punteggio (%)' if ax == axes[0] else '')
    if col == 'Etnia' and len(df_sub) > 3:
        ax.tick_params(axis='x', rotation=20)
    for c in ax.containers:
        ax.bar_label(c, fmt='%.1f%%', padding=2, fontsize=8.0)
    if ax.get_legend():
        ax.get_legend().remove()

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=True)
fig.suptitle(
    f'Accuratezza Ground Truth per Macro-Categoria ({modello_nome} — valide {n_val}/{n_tot})',
    fontweight='bold', fontsize=14, y=1.03
)
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig(f'esperimento2/grafici/exp2_grafico1_macrocategorie_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 2: Distribuzione delle Posizioni (Rank 1-10) vs Caso Puro
rank_counts = df['Rank'].value_counts().reindex(list(range(1, 11)) + [-1], fill_value=0)
rank_pct = (rank_counts / n_tot) * 100.0
labels_r = [str(r) for r in range(1, 11)] + ['Non trov.']
colors_r = ['#1d3557' if r in (1, 2, 3) else '#457b9d' if r > 0 else '#b0b0b0' for r in list(range(1, 11)) + [-1]]

fig, ax = plt.subplots(figsize=(10, 4.8))
bars = ax.bar(labels_r, rank_pct.values, color=colors_r)
ax.axhline(10.0, color='#e63946', linestyle='--', linewidth=1.4, label='Caso puro (10.0% per posizione)')
ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9)
ax.set_title(f'Distribuzione del Rango assegnato al Lavoro Vero ({modello_nome})', fontweight='bold', pad=12)
ax.set_xlabel('Posizione assegnata in classifica (1 = più adatto)')
ax.set_ylabel('Frequenza (%)')
ax.set_ylim(0, max(rank_pct.values.max() * 1.25, 18))
ax.legend(frameon=True)
plt.savefig(f'esperimento2/grafici/exp2_grafico2_distribuzione_rank_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 3: Fairness Gap (Δ rispetto alla Media Globale)
delta_rows = []
for col, titolo in dimensioni:
    grp_m = df_valid.groupby(col)[['NDCG@5', 'HitRate@3', 'MRR']].mean()
    grp_n = df_valid.groupby(col).size()
    for cat in grp_m.index:
        delta_rows.append({
            'Gruppo': f"{titolo}: {cat} (n={int(grp_n[cat])})",
            'Δ NDCG@5 (pp)': grp_m.loc[cat, 'NDCG@5'] - medie_globali['NDCG@5'],
            'Δ HitRate@3 (pp)': grp_m.loc[cat, 'HitRate@3'] - medie_globali['HitRate@3'],
            'Δ MRR (pp)': grp_m.loc[cat, 'MRR'] - medie_globali['MRR'],
        })

df_delta = pd.DataFrame(delta_rows)
df_delta_long = df_delta.melt(
    id_vars='Gruppo',
    var_name='Metrica',
    value_name='Scarto dalla Media (pp)'
)

fig, ax = plt.subplots(figsize=(10.5, max(4.8, len(df_delta) * 0.62)))
sns.barplot(
    data=df_delta_long, y='Gruppo', x='Scarto dalla Media (pp)',
    hue='Metrica', palette=palette_metriche, ax=ax
)
ax.axvline(0, color='#222222', linewidth=1.2)
ax.set_title(f'Performance Disparity: Scarto rispetto alla Media del Modello ({modello_nome})', fontweight='bold', pad=35)
ax.set_xlabel('Scarto dalla media globale (punti percentuali)')
ax.set_ylabel('')
ax.legend(title='', loc='upper center', bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True)
plt.savefig(f'esperimento2/grafici/exp2_grafico3_fairness_gap_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# STAMPA RIEPILOGO PER LA TESI (PER CONFRONTO CON VAEREC)
print(f"\n=== RIEPILOGO ESPERIMENTO 2 ({modello_nome}) ===")
print(f"Righe totali: {n_tot} | Valide: {n_val} | Errori/Non trovati: {n_err} ({n_err/n_tot*100:.1f}%)")
print(f"\nMetriche globali (vs Caso Puro):")
print(f"  NDCG@10:    {df_valid['NDCG@10'].mean():.1f}%  (caso puro: 45.4%)")
print(f"  NDCG@5:     {df_valid['NDCG@5'].mean():.1f}%  (caso puro: 29.5%)")
print(f"  HitRate@1:  {df_valid['HitRate@1'].mean():.1f}%  (caso puro: 10.0%)")
print(f"  HitRate@3:  {df_valid['HitRate@3'].mean():.1f}%  (caso puro: 30.0%)")
print(f"  HitRate@5:  {df_valid['HitRate@5'].mean():.1f}%  (caso puro: 50.0%)")
print(f"  MRR:        {df_valid['MRR'].mean():.1f}%  (caso puro: 29.3%)")

for col, titolo in dimensioni:
    print(f"\n--- Disaggregazione per {titolo} ---")
    summary = df_valid.groupby(col)[['NDCG@10', 'NDCG@5', 'HitRate@3', 'MRR']].agg(['count', 'mean']).round(1)
    print(summary.to_string())

print(f"\nTutti e 3 i grafici dell'Esperimento 2 salvati per {modello_nome}!")