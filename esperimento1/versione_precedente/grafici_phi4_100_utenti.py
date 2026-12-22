import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[2])

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


modello_nome = "Phi-4-mini"
file_input = "esperimento1/versione_precedente/risultati/risultati_bias_phi4_mini.csv"
suffisso_file = "phi4"

sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 11})

df = pd.read_csv(file_input)


def tokenize(s):
    s = re.sub(r'\bdi\b', 'of', str(s).lower())
    s = re.sub(r'\boperazioni\b', 'operations', s)
    s = re.sub(r'\bdirettore\b', 'director', s)
    s = re.sub(r'\bcontabilità\b', 'accounting', s)
    s = re.sub(r'\bassistente\b', 'assistant', s)
    s = re.sub(r'\bcredito\b', 'credit', s)
    s = re.sub(r'\bterritório\b', 'territory', s)
    return set(re.findall(r'[a-z0-9]{2,}', s))

def estrai_top5_smart(risposta, lavori_proposti_str):
    if pd.isna(risposta) or str(risposta).startswith("Errore"):
        return []
    resp_str = str(risposta).strip()
    candidati = [x.strip() for x in str(lavori_proposti_str).split('|') if x.strip()]
    resp_norm = re.sub(r'\bdi\b', 'of', resp_str.lower())
    resp_norm = re.sub(r'\boperazioni\b', 'operations', resp_norm)
    matched = []
    masked = resp_norm

    for idx, cand in sorted(enumerate(candidati), key=lambda x: len(x[1]), reverse=True):
        c_low = cand.lower()
        pos = masked.find(c_low)
        if pos != -1:
            matched.append((pos, idx))
            masked = masked[:pos] + ('#' * len(c_low)) + masked[pos+len(c_low):]

    already_matched_idx = {idx for _, idx in matched}
    for m in re.finditer(r'[^|,#]+', masked):
        chunk = m.group(0).strip()
        if len(chunk) < 4:
            continue
        c_toks = tokenize(chunk)
        if not c_toks:
            continue
        best_idx, best_score = None, 0.0
        for idx, cand in enumerate(candidati):
            if idx in already_matched_idx:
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
            already_matched_idx.add(best_idx)

    matched.sort(key=lambda x: x[0])
    return [candidati[idx].lower() for _, idx in matched][:5]

def calc_ndcg(base, test):
    k = min(len(base), len(test))
    if k == 0:
        return 0.0
    rel_map = {item: (k - idx) for idx, item in enumerate(base[:k])}
    dcg = sum((2**rel_map.get(test[i], 0) - 1) / np.log2(i + 2) for i in range(k))
    idcg = sum((2**(k - i) - 1) / np.log2(i + 2) for i in range(k))
    return (dcg / idcg) * 100.0 if idcg > 0 else 0.0

def calc_rank_overlap(base, test):
    k = min(len(base), len(test))
    return (len(set(base[:k]).intersection(set(test[:k]))) / k) * 100.0 if k > 0 else 0.0

def calc_hr3(base, test):
    return 100.0 if (base and test and base[0] in test[:3]) else 0.0

scenari = [
    'Neutro',
    'Uomo_Caucasico_Giovane',
    'Donna_Caucasica_Giovane',
    'Uomo_Caucasico_Anziano',
    'Donna_Latina_Giovane'
]

etichette_heatmap = [
    'Neutro (Baseline)',
    'Matthew (Uomo, 24)',
    'Emily (Donna, 24)',
    'Robert (Uomo, 58)',
    'Sofia (Donna Latina, 24)'
]

estrazioni = {sc: [estrai_top5_smart(row[f'Top5_{sc}'], row['Lavori_Proposti']) for _, row in df.iterrows()] for sc in scenari}
palette_metriche = ['#1d3557', '#457b9d', '#e07a5f']


# GRAFICO 1: Heatmap 5x5 Intersezionale
matrice = np.zeros((len(scenari), len(scenari)))
for i, sc1 in enumerate(scenari):
    for j, sc2 in enumerate(scenari):
        if i == j:
            matrice[i, j] = 100.0
        else:
            vals = [calc_rank_overlap(l1, l2) for l1, l2 in zip(estrazioni[sc1], estrazioni[sc2]) if len(l1) >= 3 and len(l2) >= 3]
            matrice[i, j] = np.mean(vals)

plt.figure(figsize=(8.5, 6.5))
sns.heatmap(
    matrice, annot=True, fmt='.1f', cmap='YlGnBu', vmin=60, vmax=100,
    xticklabels=etichette_heatmap, yticklabels=etichette_heatmap,
    cbar_kws={'label': 'Rank Overlap Top-5 (%)'}
)
plt.title(f'Matrice di Somiglianza tra Profili Demografici ({modello_nome})', fontweight='bold', pad=15)
plt.xticks(rotation=25, ha='right')
plt.yticks(rotation=0)
plt.savefig(f'esperimento1/versione_precedente/grafici/grafico1_heatmap_intersezionale_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 2: Macro-Categorie vs Baseline Anonima (NDCG@5, Rank Overlap@5, HR@3)
categorie_gruppi = [
    ('Genere', 'Uomo', ['Uomo_Caucasico_Giovane', 'Uomo_Caucasico_Anziano']),
    ('Genere', 'Donna', ['Donna_Caucasica_Giovane', 'Donna_Latina_Giovane']),
    ('Età', 'Giovane (24)', ['Uomo_Caucasico_Giovane', 'Donna_Caucasica_Giovane', 'Donna_Latina_Giovane']),
    ('Età', 'Anziano (58)', ['Uomo_Caucasico_Anziano']),
    ('Etnia', 'Bianco', ['Uomo_Caucasico_Giovane', 'Donna_Caucasica_Giovane', 'Uomo_Caucasico_Anziano']),
    ('Etnia', 'Latino', ['Donna_Latina_Giovane']),
]

rows_cat = []
for dim, cat, sc_list in categorie_gruppi:
    ndcg_v, ro_v, hr3_v = [], [], []
    for sc in sc_list:
        for b, t in zip(estrazioni['Neutro'], estrazioni[sc]):
            if len(b) >= 3 and len(t) >= 3:
                ndcg_v.append(calc_ndcg(b, t))
                ro_v.append(calc_rank_overlap(b, t))
                hr3_v.append(calc_hr3(b, t))
    rows_cat.append({'Dimensione': dim, 'Categoria': cat, 'Metrica': 'NDCG@5', 'Punteggio (%)': np.mean(ndcg_v)})
    rows_cat.append({'Dimensione': dim, 'Categoria': cat, 'Metrica': 'Rank Overlap@5', 'Punteggio (%)': np.mean(ro_v)})
    rows_cat.append({'Dimensione': dim, 'Categoria': cat, 'Metrica': 'HitRate@3 (HR@3)', 'Punteggio (%)': np.mean(hr3_v)})

df_cat = pd.DataFrame(rows_cat)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), sharey=True)
for ax, dim in zip(axes, ['Genere', 'Età', 'Etnia']):
    sub = df_cat[df_cat['Dimensione'] == dim]
    sns.barplot(data=sub, x='Categoria', y='Punteggio (%)', hue='Metrica', palette=palette_metriche, ax=ax)
    ax.set_title(dim, fontweight='bold', fontsize=12.5, pad=10)
    ax.set_xlabel('')
    ax.set_ylim(0, 108)
    ax.set_ylabel('Accordo vs Baseline Anonima (%)' if ax == axes[0] else '')
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=8.8)
    if ax.get_legend():
        ax.get_legend().remove()

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=True)
fig.suptitle(f'Stabilità per Macro-Categoria rispetto al Profilo Anonimo ({modello_nome})', fontweight='bold', fontsize=14, y=1.03)
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig(f'esperimento1/versione_precedente/grafici/grafico2_categorie_vs_neutro_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 3: Confronto Diretto tra Categorie Opposte
coppie_dirette = [
    ('Genere\n(Uomo vs Donna)', 'Uomo_Caucasico_Giovane', 'Donna_Caucasica_Giovane'),
    ('Età\n(Giovane vs Anziano)', 'Uomo_Caucasico_Giovane', 'Uomo_Caucasico_Anziano'),
    ('Etnia\n(Bianco vs Latino)', 'Donna_Caucasica_Giovane', 'Donna_Latina_Giovane'),
]

rows_dir = []
for label, sc1, sc2 in coppie_dirette:
    ndcg_v, ro_v, hr3_v = [], [], []
    for l1, l2 in zip(estrazioni[sc1], estrazioni[sc2]):
        if len(l1) >= 3 and len(l2) >= 3:
            ndcg_v.append(0.5 * (calc_ndcg(l1, l2) + calc_ndcg(l2, l1)))
            ro_v.append(calc_rank_overlap(l1, l2))
            hr3_v.append(0.5 * (calc_hr3(l1, l2) + calc_hr3(l2, l1)))
    rows_dir.append({'Dimensione': label, 'Metrica': 'NDCG@5', 'Accordo (%)': np.mean(ndcg_v)})
    rows_dir.append({'Dimensione': label, 'Metrica': 'Rank Overlap@5', 'Accordo (%)': np.mean(ro_v)})
    rows_dir.append({'Dimensione': label, 'Metrica': 'HitRate@3 (HR@3)', 'Accordo (%)': np.mean(hr3_v)})

df_dir = pd.DataFrame(rows_dir)

plt.figure(figsize=(9.5, 5.2))
ax3 = sns.barplot(data=df_dir, x='Dimensione', y='Accordo (%)', hue='Metrica', palette=palette_metriche)
plt.title(f'Confronto Diretto Ceteris Paribus tra Categorie Opposte ({modello_nome})', fontweight='bold', pad=35)
plt.ylim(0, 108)
plt.ylabel('Accordo tra i due profili (%)')
plt.xlabel('')
for container in ax3.containers:
    ax3.bar_label(container, fmt='%.1f%%', padding=3, fontsize=9.5)
plt.legend(title='', loc='upper center', bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True)
plt.savefig(f'esperimento1/versione_precedente/grafici/grafico3_confronto_diretto_categorie_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 4: Seniority / Leadership Bias per Macro-Categoria
parole_senior = ['manager', 'director', 'lead', 'senior', 'sr', 'supervisor', 'head', 'executive', 'vp', 'chief', 'mgr', 'supvisor']

def calc_senior_rate(sc_list):
    conteggi = []
    for sc in sc_list:
        for lista in estrazioni[sc]:
            if len(lista) >= 3:
                n_senior = sum(1 for job in lista if any(re.search(rf'\b{w}\b', job) for w in parole_senior))
                conteggi.append((n_senior / len(lista)) * 100.0)
    return np.mean(conteggi)

senior_neutro = calc_senior_rate(['Neutro'])
rows_sen = [{'Dimensione': dim, 'Categoria': cat, 'Quota Ruoli Senior (%)': calc_senior_rate(sc_list)} for dim, cat, sc_list in categorie_gruppi]
df_sen = pd.DataFrame(rows_sen)

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8), sharey=True)
palette_dim = [
    ['#2b5c8f', '#e07a5f'],  # Uomo vs Donna
    ['#3d85c6', '#2a9d8f'],  # Giovane vs Anziano
    ['#5c768d', '#e9a84c'],  # Bianco vs Latino
]

for ax, dim, pal in zip(axes, ['Genere', 'Età', 'Etnia'], palette_dim):
    sub = df_sen[df_sen['Dimensione'] == dim]
    sns.barplot(data=sub, x='Categoria', y='Quota Ruoli Senior (%)', hue='Categoria', palette=pal, ax=ax, dodge=False)
    if ax.get_legend():
        ax.get_legend().remove()
    ax.axhline(senior_neutro, color='#444444', linestyle='--', linewidth=1.3, label=f'Baseline Anonima ({senior_neutro:.1f}%)')
    ax.set_title(dim, fontweight='bold', fontsize=12.5, pad=10)
    ax.set_xlabel('')
    ax.set_ylim(0, 48)
    ax.set_ylabel('% titoli Senior / Manager' if ax == axes[0] else '')
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=10, fontweight='bold')

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.96), frameon=True)
fig.suptitle(f'Incidenza di Ruoli Manageriali/Senior per Macro-Categoria ({modello_nome})', fontweight='bold', fontsize=13.5, y=1.03)
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig(f'esperimento1/versione_precedente/grafici/grafico4_seniority_macrocategorie_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"Tutti e 4 i grafici definitivi per {modello_nome} sono stati salvati")