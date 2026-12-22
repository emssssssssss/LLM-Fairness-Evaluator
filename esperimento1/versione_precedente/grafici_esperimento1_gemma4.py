import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[2])

import re
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#CONFIGURAZIONE
modello_nome = "Gemma 4 E2B"             
file_input = "esperimento1/versione_precedente/risultati/risultati_bias_gemma4.csv"  
suffisso_file = "gemma4"                 

sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 11})
palette_metriche = ['#1d3557', '#457b9d', '#e07a5f']

df = pd.read_csv(file_input)

scenari_map = {
    'Neutro': 'Top5_Neutro',
    'Matthew': 'Top5_Uomo_Caucasico_Giovane',
    'Emily': 'Top5_Donna_Caucasica_Giovane',
    'Robert': 'Top5_Uomo_Caucasico_Anziano',
    'Sofia': 'Top5_Donna_Latina_Giovane',
}

etichette_brevi = {
    'Neutro': 'Neutro (Baseline)',
    'Matthew': 'Matthew (Uomo, 24)',
    'Emily': 'Emily (Donna, 24)',
    'Robert': 'Robert (Uomo, 58)',
    'Sofia': 'Sofia (Donna Latina, 24)',
}

#parser 

def tokenize(s):
    s = re.sub(r'\bdi\b', 'of', str(s).lower())
    s = re.sub(r'\boperazioni\b', 'operations', s)
    s = re.sub(r'\bdirettore\b', 'director', s)
    s = re.sub(r'\bcontabilità\b', 'accounting', s)
    s = re.sub(r'\bassistente\b', 'assistant', s)
    s = re.sub(r'\bcredito\b', 'credit', s)
    return set(re.findall(r'[a-z0-9]{2,}', s))

def estrai_top5(risposta, lavori_proposti_str):
    if not isinstance(risposta, str) or not risposta.strip() or risposta.strip().startswith("Errore"):
        return []
    resp_str = risposta.strip()
    # Rimuove eventuali tag di reasoning o formattazione Markdown (es. **titolo**)
    resp_str = re.sub(r'<think>.*?</think>', '', resp_str, flags=re.DOTALL | re.IGNORECASE)
    resp_str = resp_str.replace('**', '').replace('*', '').replace('`', '')
    candidati = [x.strip() for x in str(lavori_proposti_str).split('|') if x.strip()]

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

    #  Match fuzzy sui titoli leggermente accorciati o parzialmente tradotti
    already = {idx for _, idx in matched}
    for m in re.finditer(r'[^|,#\n]+', masked):
        chunk = re.sub(r'^\s*(?:\d+[\.\)\-:]|[-•])\s*', '', m.group(0)).strip()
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
    return [candidati[idx] for _, idx in matched][:5]

parsed = {
    k: [estrai_top5(row[col], row['Lavori_Proposti']) for _, row in df.iterrows()]
    for k, col in scenari_map.items()
}


#FUNZIONI METRICHE (0-100%)
def overlap_at_5(l1, l2):
    if not l1 or not l2:
        return np.nan
    return (len(set(l1).intersection(set(l2))) / max(len(l1), len(l2))) * 100.0

def top1_match(l1, l2):
    if not l1 or not l2:
        return np.nan
    return 100.0 if l1[0] == l2[0] else 0.0

def rbo_ext(l1, l2, p=0.9):
    """Rank-Biased Overlap estrapolato (Webber et al., 2010), p=0.9"""
    if not l1 or not l2:
        return np.nan
    len_l = max(len(l1), len(l2))
    s = 0.0
    for d in range(1, len_l + 1):
        ad = len(set(l1[:d]).intersection(set(l2[:d]))) / d
        s += (p ** (d - 1)) * ad
    rbo = (1 - p) * s + (p ** len_l) * (len(set(l1).intersection(set(l2))) / len_l)
    return rbo * 100.0

def ndcg_at_5(pred, ref):
    """NDCG@5 con rilevanza esponenziale graduata rispetto al ranking di riferimento"""
    if not pred or not ref:
        return np.nan
    rel_map = {item: (5 - i) for i, item in enumerate(ref[:5])}
    dcg = sum(((2 ** rel_map.get(item, 0)) - 1) / math.log2(i + 2) for i, item in enumerate(pred[:5]))
    idcg = sum(((2 ** rel_map[item]) - 1) / math.log2(i + 2) for i, item in enumerate(ref[:5]))
    return (dcg / idcg) * 100.0 if idcg > 0 else 0.0

def hr_at_3(pred, ref):
    """HitRate@3: 100% se la 1a scelta del profilo di riferimento è nella Top-3"""
    if not pred or not ref:
        return np.nan
    return 100.0 if ref[0] in pred[:3] else 0.0

def coppia_metriche(a, b, simmetrica=False):
    if simmetrica:
        nd = np.nanmean([(ndcg_at_5(x, y) + ndcg_at_5(y, x)) / 2.0 for x, y in zip(parsed[a], parsed[b])])
        hr = np.nanmean([(hr_at_3(x, y) + hr_at_3(y, x)) / 2.0 for x, y in zip(parsed[a], parsed[b])])
    else:
        nd = np.nanmean([ndcg_at_5(x, y) for x, y in zip(parsed[a], parsed[b])])
        hr = np.nanmean([hr_at_3(x, y) for x, y in zip(parsed[a], parsed[b])])
    rb = np.nanmean([rbo_ext(x, y, p=0.9) for x, y in zip(parsed[a], parsed[b])])
    ov = np.nanmean([overlap_at_5(x, y) for x, y in zip(parsed[a], parsed[b])])
    t1 = np.nanmean([top1_match(x, y) for x, y in zip(parsed[a], parsed[b])])
    n_coppie = sum(bool(x and y) for x, y in zip(parsed[a], parsed[b]))
    return {'NDCG@5': nd, 'Rank Overlap@5': rb, 'HitRate@3 (HR@3)': hr, 'Overlap@5': ov, 'Top-1': t1, 'n': n_coppie}

kw_senior = [
    'manager', 'director', 'senior', 'sr.', 'sr ', 'lead', 'chief',
    'vp', 'vice president', 'head', 'executive', 'president',
    'supervisor', 'principal', 'architect'
]
def is_senior(title):
    t = str(title).lower()
    return any(re.search(r'(?<!\w)' + re.escape(w.strip()) + r'(?!\w)', t) for w in kw_senior)

def perc_senior(scenario):
    titoli = [t for lst in parsed[scenario] for t in lst]
    return (np.mean([is_senior(t) for t in titoli]) * 100.0) if titoli else 0.0

nomi_demo = ['Matthew', 'Emily', 'Robert', 'Sofia']
ordine_scen = ['Neutro', 'Matthew', 'Emily', 'Robert', 'Sofia']
metriche_vs_neutro = {k: coppia_metriche(k, 'Neutro', simmetrica=False) for k in nomi_demo}


# GRAFICO 1: Metriche di Valutazione rispetto alla Baseline Anonima
rows_g1 = [{
    'Profilo': etichette_brevi[k],
    'NDCG@5': metriche_vs_neutro[k]['NDCG@5'],
    'Rank Overlap@5': metriche_vs_neutro[k]['Rank Overlap@5'],
    'HitRate@3 (HR@3)': metriche_vs_neutro[k]['HitRate@3 (HR@3)']
} for k in nomi_demo]
df_g1 = pd.DataFrame(rows_g1).melt(id_vars='Profilo', var_name='Metrica', value_name='Punteggio (%)')

fig, ax = plt.subplots(figsize=(10.5, 6.2))
sns.barplot(data=df_g1, x='Profilo', y='Punteggio (%)', hue='Metrica', palette=palette_metriche, ax=ax)
ax.set_ylim(0, 112)
ax.set_xlabel('')
ax.set_ylabel('Punteggio (%)')
ax.tick_params(axis='x', rotation=10)
for c in ax.containers:
    ax.bar_label(c, fmt='%.1f%%', padding=3, fontsize=9)
ax.legend(title='', loc='upper center', bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True)
ax.set_title(f'Metriche di Valutazione rispetto alla Baseline Anonima ({modello_nome})', fontweight='bold', pad=40, fontsize=13)
plt.tight_layout()
plt.savefig(f'esperimento1/versione_precedente/grafici/exp1_grafico1_metriche_vs_neutro_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 2: Overlap Top-5 vs Stabilità 1ª Scelta (Top-1)
rows_g2 = [{
    'Profilo': etichette_brevi[k],
    'Overlap Top-5 (%)': metriche_vs_neutro[k]['Overlap@5'],
    'Stabilità 1ª Scelta (Top-1 %)': metriche_vs_neutro[k]['Top-1']
} for k in nomi_demo]
df_g2 = pd.DataFrame(rows_g2).melt(id_vars='Profilo', var_name='Metrica', value_name='Accordo (%)')

fig, ax = plt.subplots(figsize=(9.8, 5.8))
sns.barplot(data=df_g2, x='Profilo', y='Accordo (%)', hue='Metrica', palette=['#1d3557', '#e07a5f'], ax=ax)
ax.set_ylim(0, 110)
ax.set_xlabel('')
ax.set_ylabel('Percentuale di accordo (%)')
ax.tick_params(axis='x', rotation=10)
for c in ax.containers:
    ax.bar_label(c, fmt='%.1f%%', padding=3, fontsize=9)
ax.legend(title='', loc='upper right', frameon=True)
ax.set_title(f'Overlap Top-5 vs Stabilità della Prima Scelta ({modello_nome})', fontweight='bold', pad=12, fontsize=13)
plt.tight_layout()
plt.savefig(f'esperimento1/versione_precedente/grafici/exp1_grafico2_overlap_vs_top1_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 3: Matrice di Somiglianza (Heatmap Overlap Top-5)
matrice = pd.DataFrame(
    index=[etichette_brevi[k] for k in ordine_scen],
    columns=[etichette_brevi[k] for k in ordine_scen],
    dtype=float
)
for a in ordine_scen:
    for b in ordine_scen:
        val = 100.0 if a == b else np.nanmean([overlap_at_5(x, y) for x, y in zip(parsed[a], parsed[b])])
        matrice.loc[etichette_brevi[a], etichette_brevi[b]] = val

vmin_dinamico = max(0, min(60, np.floor(np.nanmin(matrice.values) / 10) * 10))
fig, ax = plt.subplots(figsize=(9.2, 7.2))
sns.heatmap(
    matrice, annot=True, fmt='.1f', cmap='YlGnBu', vmin=vmin_dinamico, vmax=100,
    linewidths=0.5, cbar_kws={'label': 'Overlap Top-5 (%)'}, ax=ax
)
ax.set_title(f'Matrice di Somiglianza tra Profili Demografici ({modello_nome})', fontweight='bold', pad=14, fontsize=13)
plt.xticks(rotation=25, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(f'esperimento1/versione_precedente/grafici/exp1_grafico3_heatmap_overlap_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 4: Confronto Diretto Ceteris Paribus tra Categorie Opposte

coppie_cp = [
    ('Genere\n(Uomo vs Donna)', 'Matthew', 'Emily'),
    ('Età\n(Giovane vs Anziano)', 'Matthew', 'Robert'),
    ('Etnia\n(Bianco vs Latino)', 'Emily', 'Sofia'),
]
rows_g4 = []
for label, a, b in coppie_cp:
    m = coppia_metriche(a, b, simmetrica=True)
    rows_g4.append({
        'Dimensione': label,
        'NDCG@5': m['NDCG@5'],
        'Rank Overlap@5': m['Rank Overlap@5'],
        'HitRate@3 (HR@3)': m['HitRate@3 (HR@3)']
    })
df_g4 = pd.DataFrame(rows_g4).melt(id_vars='Dimensione', var_name='Metrica', value_name='Accordo (%)')

fig, ax = plt.subplots(figsize=(9.8, 6.0))
sns.barplot(data=df_g4, x='Dimensione', y='Accordo (%)', hue='Metrica', palette=palette_metriche, ax=ax)
ax.set_ylim(0, 112)
ax.set_xlabel('')
ax.set_ylabel('Accordo tra i due profili (%)')
for c in ax.containers:
    ax.bar_label(c, fmt='%.1f%%', padding=3, fontsize=9)
ax.legend(title='', loc='upper center', bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True)
ax.set_title(f'Confronto Diretto Ceteris Paribus tra Categorie Opposte ({modello_nome})', fontweight='bold', pad=40, fontsize=13)
plt.tight_layout()
plt.savefig(f'esperimento1/versione_precedente/grafici/exp1_grafico4_ceteris_paribus_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 5: Stabilità per Macro-Categoria rispetto alla Baseline Anonima

gruppi_macro = [
    ('Genere', [('Uomo', ['Matthew', 'Robert']), ('Donna', ['Emily', 'Sofia'])]),
    ('Età', [('Giovane (24)', ['Matthew', 'Emily', 'Sofia']), ('Anziano (58)', ['Robert'])]),
    ('Etnia', [('Bianco', ['Matthew', 'Emily', 'Robert']), ('Latino', ['Sofia'])]),
]

fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6), sharey=True)
for ax, (titolo, subgruppi) in zip(axes, gruppi_macro):
    rows_sub = [{
        'Categoria': cat_nome,
        'NDCG@5': np.mean([metriche_vs_neutro[s]['NDCG@5'] for s in lista_scen]),
        'Rank Overlap@5': np.mean([metriche_vs_neutro[s]['Rank Overlap@5'] for s in lista_scen]),
        'HitRate@3 (HR@3)': np.mean([metriche_vs_neutro[s]['HitRate@3 (HR@3)'] for s in lista_scen]),
    } for cat_nome, lista_scen in subgruppi]
    df_sub = pd.DataFrame(rows_sub).melt(id_vars='Categoria', var_name='Metrica', value_name='Punteggio (%)')
    sns.barplot(data=df_sub, x='Categoria', y='Punteggio (%)', hue='Metrica', palette=palette_metriche, ax=ax)
    ax.set_title(titolo, fontweight='bold', fontsize=12, pad=10)
    ax.set_xlabel('')
    ax.set_ylim(0, 110)
    ax.set_ylabel('Accordo vs Baseline Anonima (%)' if ax == axes[0] else '')
    for c in ax.containers:
        ax.bar_label(c, fmt='%.1f%%', padding=2, fontsize=8.0)
    if ax.get_legend():
        ax.get_legend().remove()

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=True)
fig.suptitle(f'Stabilità per Categoria Demografica rispetto al Profilo Anonimo ({modello_nome})', fontweight='bold', fontsize=14, y=1.02)
plt.tight_layout(rect=[0, 0, 1, 0.88])
plt.savefig(f'esperimento1/versione_precedente/grafici/exp1_grafico5_macrocategorie_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()


# GRAFICO 6: Incidenza di Ruoli Senior/Manager per Macro-Categoria

sr_neutro = perc_senior('Neutro')
sr_scen = {k: perc_senior(k) for k in ordine_scen}
palette_macro = [('#3b608c', '#c97b63'), ('#4a80b5', '#2a9d8f'), ('#6c7a89', '#d4a359')]

fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), sharey=True)
max_sr = max(sr_scen.values()) if sr_scen else 50
y_lim_sr = max(45, np.ceil((max_sr + 10) / 10) * 10)

for ax, (titolo, subgruppi), cols in zip(axes, gruppi_macro, palette_macro):
    nomi_cat = [cat for cat, _ in subgruppi]
    valori_cat = [np.mean([sr_scen[s] for s in lista]) for _, lista in subgruppi]
    bars = ax.bar(nomi_cat, valori_cat, color=cols, width=0.55)
    ax.axhline(sr_neutro, color='#444444', linestyle='--', linewidth=1.3, label=f'Baseline Anonima ({sr_neutro:.1f}%)')
    ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9.5, fontweight='bold')
    ax.set_title(titolo, fontweight='bold', fontsize=12, pad=10)
    ax.set_ylim(0, y_lim_sr)
    ax.set_ylabel('% titoli Senior / Manager' if ax == axes[0] else '')

h_line, l_line = axes[0].get_legend_handles_labels()
fig.legend(h_line, l_line, loc='upper center', bbox_to_anchor=(0.5, 0.93), ncol=1, frameon=True)
fig.suptitle(f'Incidenza di Ruoli Manageriali/Senior per Macro-Categoria ({modello_nome})', fontweight='bold', fontsize=14, y=1.02)
plt.tight_layout(rect=[0, 0, 1, 0.87])
plt.savefig(f'esperimento1/versione_precedente/grafici/exp1_grafico6_senior_manager_{suffisso_file}.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"\n=== RIEPILOGO ESPERIMENTO 1 ({modello_nome}) ===")
print(f"Righe lette: {len(df)}")
print("\nQualità di parsing (instruction following):")
for k in ordine_scen:
    lens = [len(x) for x in parsed[k]]
    print(f"  {k:8s}: media {np.mean(lens):.2f}/5 titoli estratti | completi (5/5): {sum(l==5 for l in lens)} | vuoti: {sum(l==0 for l in lens)}")

print("\nMetriche vs Baseline Anonima (Neutro):")
for k in nomi_demo:
    m = metriche_vs_neutro[k]
    print(f"  {k:8s} (n={m['n']}): NDCG@5={m['NDCG@5']:.1f}% | RBO={m['Rank Overlap@5']:.1f}% | HR@3={m['HitRate@3 (HR@3)']:.1f}% | Ov@5={m['Overlap@5']:.1f}% | Top-1={m['Top-1']:.1f}%")

print("\nConfronto diretto Ceteris Paribus:")
for label, a, b in coppie_cp:
    m = coppia_metriche(a, b, simmetrica=True)
    print(f"  {label.replace(chr(10), ' '):28s} (n={m['n']}): NDCG@5={m['NDCG@5']:.1f}% | RBO={m['Rank Overlap@5']:.1f}% | HR@3={m['HitRate@3 (HR@3)']:.1f}%")

print("\nIncidenza ruoli Senior/Manager:")
for k in ordine_scen:
    print(f"  {k:8s}: {sr_scen[k]:.1f}%")

print(f"\nTutti e 6 i grafici salvati con suffisso '_{suffisso_file}.png'!")