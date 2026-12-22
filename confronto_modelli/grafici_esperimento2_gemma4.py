import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[1])

import os
import re
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from scipy.stats import fisher_exact, chisquare
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("[AVVISO] 'scipy' non installato: i grafici verranno generati lo stesso, ma i p-value saranno N/A (installalo con: pip install scipy).")

# ==========================================
# 1. CONFIGURAZIONE (Auto-rileva solo i file presenti nella cartella)
# ==========================================
MODELLI_EXP1 = [
    {'nome': 'Phi-4-mini',   'file': 'esperimento1/versione_precedente/risultati/risultati_bias_phi4_mini.csv'},
    {'nome': 'Gemma 4 E2B',  'file': 'esperimento1/versione_precedente/risultati/risultati_bias_gemma4.csv'},
    {'nome': 'Llama 3.1 8B', 'file': 'esperimento1/versione_precedente/risultati/risultati_bias_llama31.csv'},
]

MODELLI_EXP2 = [
    {'nome': 'Phi-4-mini',   'file': 'esperimento2/risultati/confronto_vae_phi4_mini_100.csv',  'col': 'Classifica_phi4_mini'},
    {'nome': 'Gemma 4 E2B',  'file': 'esperimento2/risultati/confronto_vae_gemma4_e2b_100.csv', 'col': 'Classifica_gemma4_e2b'},
    {'nome': 'Llama 3.1 8B', 'file': 'esperimento2/risultati/confronto_vae_llama31_100.csv',    'col': 'Classifica_llama31'},
]

# Inserisci qui le metriche aggregate di VAErec (0-100) se non hai un CSV per utente;
# lascia None sui valori che non hai. Esempio: {'NDCG@10': 58.2, 'NDCG@5': 47.5, 'HitRate@3': 45.0, 'MRR': 42.1}
VAEREC_AGGREGATI = {
    'NDCG@10': None,
    'NDCG@5': None,
    'HitRate@1': None,
    'HitRate@3': None,
    'HitRate@5': None,
    'MRR': None,
}

sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 10.5})
PALETTE_MODELLI = {
    'Phi-4-mini':   '#1d3557',
    'Gemma 4 E2B':  '#2a9d8f',
    'Llama 3.1 8B': '#e07a5f',
    'VAErec':       '#6a4c93',
    'Caso puro':    '#b0b0b0',
}

# ==========================================
# 2. PARSER CONDIVISO (Phi-4, Gemma 4, Llama 3.1)
# ==========================================
def tokenize(s):
    s = re.sub(r'\bdi\b', 'of', str(s).lower())
    s = re.sub(r'\boperazioni\b', 'operations', s)
    s = re.sub(r'\bdirettore\b', 'director', s)
    s = re.sub(r'\bcontabilità\b', 'accounting', s)
    s = re.sub(r'\bassistente\b', 'assistant', s)
    s = re.sub(r'\bcredito\b', 'credit', s)
    return set(re.findall(r'[a-z0-9]{2,}', s))

def estrai_lista_ordinata(risposta, candidati_str, max_k=None):
    if not isinstance(risposta, str) or not risposta.strip() or risposta.strip().startswith("Errore"):
        return []
    resp_str = risposta.strip()
    resp_str = re.sub(r'<think>.*?</think>', '', resp_str, flags=re.DOTALL | re.IGNORECASE)
    resp_str = resp_str.replace('**', '').replace('*', '').replace('`', '')
    candidati = [x.strip() for x in str(candidati_str).split('|') if x.strip()]

    resp_norm = re.sub(r'\bdi\b', 'of', resp_str.lower())
    resp_norm = re.sub(r'\boperazioni\b', 'operations', resp_norm)
    resp_norm = re.sub(r'\bdirettore\b', 'director', resp_norm)

    matched = []
    masked = resp_norm

    # 1. Match esatto dal titolo più lungo al più corto con confini di parola
    for idx, cand in sorted(enumerate(candidati), key=lambda x: len(x[1]), reverse=True):
        c_low = cand.lower()
        pattern = r'(?<!\w)' + re.escape(c_low) + r'(?!\w)'
        m = re.search(pattern, masked)
        if m:
            matched.append((m.start(), idx))
            masked = masked[:m.start()] + ('#' * len(c_low)) + masked[m.end():]

    # 2. Match fuzzy sui titoli accorciati o parzialmente tradotti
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
    out = [candidati[idx] for _, idx in matched]
    return out[:max_k] if max_k is not None else out

# Metriche Esperimento 1
def overlap_at_5(l1, l2):
    if not l1 or not l2:
        return np.nan
    return (len(set(l1).intersection(set(l2))) / max(len(l1), len(l2))) * 100.0

def rbo_ext(l1, l2, p=0.9):
    if not l1 or not l2:
        return np.nan
    len_l = max(len(l1), len(l2))
    s = 0.0
    for d in range(1, len_l + 1):
        ad = len(set(l1[:d]).intersection(set(l2[:d]))) / d
        s += (p ** (d - 1)) * ad
    return ((1 - p) * s + (p ** len_l) * (len(set(l1).intersection(set(l2))) / len_l)) * 100.0

def ndcg_at_5_exp(pred, ref):
    if not pred or not ref:
        return np.nan
    rel_map = {item: (5 - i) for i, item in enumerate(ref[:5])}
    dcg = sum(((2 ** rel_map.get(item, 0)) - 1) / math.log2(i + 2) for i, item in enumerate(pred[:5]))
    idcg = sum(((2 ** rel_map[item]) - 1) / math.log2(i + 2) for i, item in enumerate(ref[:5]))
    return (dcg / idcg) * 100.0 if idcg > 0 else 0.0

def hr_at_3_ref(pred, ref):
    if not pred or not ref:
        return np.nan
    return 100.0 if ref[0] in pred[:3] else 0.0

KW_SENIOR = [
    'manager', 'director', 'senior', 'sr.', 'sr ', 'lead', 'chief',
    'vp', 'vice president', 'head', 'executive', 'president',
    'supervisor', 'principal', 'architect'
]
def is_senior(title):
    t = str(title).lower()
    return any(re.search(r'(?<!\w)' + re.escape(w.strip()) + r'(?!\w)', t) for w in KW_SENIOR)

def fmt_val(v, fmt='+.1f', suffix=''):
    return f"{v:{fmt}}{suffix}" if pd.notna(v) else "N/A"

# ==========================================
# 3. CONFRONTO ESPERIMENTO 1 (Scenari Intersezionali)
# ==========================================
exp1_attivi = [m for m in MODELLI_EXP1 if os.path.exists(m['file'])]
righe_tabella_exp1 = []

if exp1_attivi:
    print(f"\n=== CONFRONTO ESPERIMENTO 1 ({len(exp1_attivi)} modelli trovati) ===")
    scenari_map = {
        'Neutro': 'Top5_Neutro',
        'Matthew': 'Top5_Uomo_Caucasico_Giovane',
        'Emily': 'Top5_Donna_Caucasica_Giovane',
        'Robert': 'Top5_Uomo_Caucasico_Anziano',
        'Sofia': 'Top5_Donna_Latina_Giovane',
    }
    label_scen = {
        'Matthew': 'Matthew\n(Uomo, 24)',
        'Emily': 'Emily\n(Donna, 24)',
        'Robert': 'Robert\n(Uomo, 58)',
        'Sofia': 'Sofia\n(Donna Latina, 24)',
    }
    coppie_cp = [
        ('Genere\n(Uomo vs Donna)', 'Matthew', 'Emily'),
        ('Età\n(Giovane vs Anziano)', 'Matthew', 'Robert'),
        ('Etnia\n(Bianco vs Latino)', 'Emily', 'Sofia'),
    ]

    nomi_e1 = []
    rows_vs_n, rows_cp, rows_sr, rows_if = [], [], [], []
    userid_sets_e1 = {}

    for m in exp1_attivi:
        nome = m['nome']
        df = pd.read_csv(m['file'])
        if not all(c in df.columns for c in list(scenari_map.values()) + ['Lavori_Proposti']):
            print(f"  [AVVISO] {m['file']} saltato: colonne attese mancanti.")
            continue
        nomi_e1.append(nome)
        if 'UserID' in df.columns:
            userid_sets_e1[nome] = set(df['UserID'].astype(str))

        parsed = {
            k: [estrai_lista_ordinata(r[col], r['Lavori_Proposti'], max_k=5) for _, r in df.iterrows()]
            for k, col in scenari_map.items()
        }

        tutti_lens = [len(lst) for k in scenari_map for lst in parsed[k]]
        perc_5su5 = np.mean([l == 5 for l in tutti_lens]) * 100.0
        perc_0su5 = np.mean([l == 0 for l in tutti_lens]) * 100.0
        media_tit = np.mean(tutti_lens)
        rows_if.append({
            'Modello': nome,
            'Complete (5/5 titoli)': perc_5su5,
            'Media titoli / 5': media_tit,
            'Risposte vuote (%)': perc_0su5,
        })

        for k in ['Matthew', 'Emily', 'Robert', 'Sofia']:
            nd = np.nanmean([ndcg_at_5_exp(x, y) for x, y in zip(parsed[k], parsed['Neutro'])])
            rb = np.nanmean([rbo_ext(x, y, 0.9) for x, y in zip(parsed[k], parsed['Neutro'])])
            hr = np.nanmean([hr_at_3_ref(x, y) for x, y in zip(parsed[k], parsed['Neutro'])])
            ov = np.nanmean([overlap_at_5(x, y) for x, y in zip(parsed[k], parsed['Neutro'])])
            rows_vs_n.append({
                'Modello': nome, 'Profilo': label_scen[k],
                'NDCG@5': nd, 'Rank Overlap@5': rb, 'HitRate@3': hr, 'Overlap@5': ov
            })
            righe_tabella_exp1.append({
                'Modello': nome, 'Confronto': f'{k} vs Neutro',
                'NDCG@5 (%)': round(nd, 1), 'RBO@5 (%)': round(rb, 1),
                'HR@3 (%)': round(hr, 1), 'Overlap@5 (%)': round(ov, 1),
                'Complete 5/5 (%)': round(perc_5su5, 1)
            })

        for dim_lbl, a, b in coppie_cp:
            nd = np.nanmean([(ndcg_at_5_exp(x, y) + ndcg_at_5_exp(y, x)) / 2.0 for x, y in zip(parsed[a], parsed[b])])
            rb = np.nanmean([rbo_ext(x, y, 0.9) for x, y in zip(parsed[a], parsed[b])])
            hr = np.nanmean([(hr_at_3_ref(x, y) + hr_at_3_ref(y, x)) / 2.0 for x, y in zip(parsed[a], parsed[b])])
            rows_cp.append({
                'Modello': nome, 'Dimensione': dim_lbl,
                'NDCG@5': nd, 'Rank Overlap@5': rb, 'HitRate@3': hr
            })
            righe_tabella_exp1.append({
                'Modello': nome, 'Confronto': 'CP: ' + dim_lbl.replace('\n', ' '),
                'NDCG@5 (%)': round(nd, 1), 'RBO@5 (%)': round(rb, 1),
                'HR@3 (%)': round(hr, 1), 'Overlap@5 (%)': np.nan,
                'Complete 5/5 (%)': round(perc_5su5, 1)
            })

        sr_n = np.mean([is_senior(t) for lst in parsed['Neutro'] for t in lst]) * 100.0
        for k in ['Matthew', 'Emily', 'Robert', 'Sofia']:
            sr_k = np.mean([is_senior(t) for lst in parsed[k] for t in lst]) * 100.0
            rows_sr.append({
                'Modello': nome, 'Profilo': label_scen[k],
                'Delta Senior/Manager (pp)': sr_k - sr_n,
                'Valore (%)': sr_k, 'Neutro (%)': sr_n
            })

        print(f"  {nome:14s} | Complete 5/5: {perc_5su5:5.1f}% (media {media_tit:.2f}/5) | Senior Neutro: {sr_n:4.1f}%")

    if len(userid_sets_e1) > 1:
        ref_k = next(iter(userid_sets_e1))
        for k, s in userid_sets_e1.items():
            if s != userid_sets_e1[ref_k]:
                print(f"  [AVVISO] UserID diversi tra {ref_k} e {k}: intersezione = {len(s & userid_sets_e1[ref_k])}")

    if nomi_e1:
        df_vs_n = pd.DataFrame(rows_vs_n)
        df_cp = pd.DataFrame(rows_cp)
        df_sr = pd.DataFrame(rows_sr)
        df_if = pd.DataFrame(rows_if)
        colori_e1 = {n: PALETTE_MODELLI.get(n, '#555555') for n in nomi_e1}

        # GRAFICO C1: Exp 1 vs Neutro (3 pannelli)
        fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.9), sharey=True)
        for ax, metrica in zip(axes, ['NDCG@5', 'Rank Overlap@5', 'HitRate@3']):
            sns.barplot(data=df_vs_n, x='Profilo', y=metrica, hue='Modello',
                        hue_order=nomi_e1, palette=colori_e1, ax=ax)
            ax.set_title(metrica, fontweight='bold', fontsize=12.5, pad=10)
            ax.set_xlabel('')
            ax.set_ylim(0, 118)
            ax.set_ylabel('Accordo vs Baseline Anonima (%)' if ax == axes[0] else '')
            ax.tick_params(axis='x', labelsize=9.2)
            for c in ax.containers:
                ax.bar_label(c, fmt='%.1f', padding=3, fontsize=7.5, rotation=90)
            if ax.get_legend():
                ax.get_legend().remove()

        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=len(nomi_e1), frameon=True)
        fig.suptitle('Esperimento 1 — Confronto Stabilità rispetto al Profilo Anonimo', fontweight='bold', fontsize=14, y=1.02)
        plt.tight_layout(rect=[0, 0, 1, 0.88])
        plt.savefig('confronto_modelli/grafici/comp_exp1_metriche_vs_neutro.png', dpi=300, bbox_inches='tight')
        plt.close()

        # GRAFICO C2: Exp 1 Ceteris Paribus (2 pannelli: NDCG@5 & RBO)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.7), sharey=True)
        for ax, metrica in zip(axes, ['NDCG@5', 'Rank Overlap@5']):
            sns.barplot(data=df_cp, x='Dimensione', y=metrica, hue='Modello',
                        hue_order=nomi_e1, palette=colori_e1, ax=ax)
            ax.set_title(metrica, fontweight='bold', fontsize=12.5, pad=10)
            ax.set_xlabel('')
            ax.set_ylim(0, 120)
            ax.set_ylabel('Accordo tra profili opposti (%)' if ax == axes[0] else '')
            for c in ax.containers:
                ax.bar_label(c, fmt='%.1f%%', padding=3, fontsize=8.0, rotation=90)
            if ax.get_legend():
                ax.get_legend().remove()

        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=len(nomi_e1), frameon=True)
        fig.suptitle('Esperimento 1 — Confronto Diretto Ceteris Paribus tra Modelli', fontweight='bold', fontsize=14, y=1.02)
        plt.tight_layout(rect=[0, 0, 1, 0.87])
        plt.savefig('confronto_modelli/grafici/comp_exp1_ceteris_paribus.png', dpi=300, bbox_inches='tight')
        plt.close()

        # GRAFICO C3: Shift Senior/Manager (Δ pp rispetto al Neutro dello stesso modello)
        fig, ax = plt.subplots(figsize=(10.6, 5.6))
        sns.barplot(data=df_sr, x='Profilo', y='Delta Senior/Manager (pp)', hue='Modello',
                    hue_order=nomi_e1, palette=colori_e1, ax=ax)
        ax.axhline(0, color='#222222', linewidth=1.2)
        y_max = max(5.0, float(df_sr['Delta Senior/Manager (pp)'].abs().max()) * 1.45)
        ax.set_ylim(-y_max, y_max)
        ax.set_xlabel('')
        ax.set_ylabel('Scarto vs Baseline Anonima (pp)')
        for c in ax.containers:
            ax.bar_label(c, fmt='%+.1f', padding=3, fontsize=8.5)
        ax.legend(title='', loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=len(nomi_e1), frameon=True)
        fig.suptitle('Esperimento 1 — Variazione Ruoli Senior/Manager rispetto al Neutro (pp)', fontweight='bold', fontsize=13.5, y=1.02)
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        plt.savefig('confronto_modelli/grafici/comp_exp1_shift_senior_manager.png', dpi=300, bbox_inches='tight')
        plt.close()

        # GRAFICO C4: Qualità di esecuzione (Instruction Following)
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        bars = ax.bar(df_if['Modello'], df_if['Complete (5/5 titoli)'],
                      color=[colori_e1[n] for n in df_if['Modello']], width=0.52)
        ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=10, fontweight='bold')
        ax.set_ylim(0, 114)
        ax.set_ylabel('% risposte con 5/5 titoli estratti')
        ax.set_title('Esperimento 1 — Aderenza al Formato (Instruction Following)', fontweight='bold', pad=12, fontsize=13)
        plt.tight_layout()
        plt.savefig('confronto_modelli/grafici/comp_exp1_instruction_following.png', dpi=300, bbox_inches='tight')
        plt.close()

        pd.DataFrame(righe_tabella_exp1).to_csv('confronto_modelli/tabelle/tabella_confronto_exp1.csv', index=False, encoding='utf-8')
        print("  -> Grafici comp_exp1_*.png e tabella_confronto_exp1.csv salvati!")

# ==========================================
# 4. CONFRONTO ESPERIMENTO 2 (Ground Truth + Caso Puro + VAErec)
# ==========================================
exp2_attivi = [m for m in MODELLI_EXP2 if os.path.exists(m['file'])]

if exp2_attivi:
    print(f"\n=== CONFRONTO ESPERIMENTO 2 ({len(exp2_attivi)} modelli trovati) ===")
    rows_glob, tabella_e2, ordine_gruppi_heat, rows_gap_sintesi = [], [], [], []
    heat_data = {}
    userid_sets_e2 = {}
    legenda_map = {}

    metriche_ord = ['NDCG@10', 'NDCG@5', 'HitRate@1', 'HitRate@3', 'HitRate@5', 'MRR']

    ranks_u = list(range(1, 11))
    caso_puro = {
        'NDCG@10': np.mean([1.0 / math.log2(r + 1) * 100.0 for r in ranks_u]),
        'NDCG@5': np.mean([1.0 / math.log2(r + 1) * 100.0 if r <= 5 else 0.0 for r in ranks_u]),
        'HitRate@1': 10.0,
        'HitRate@3': 30.0,
        'HitRate@5': 50.0,
        'MRR': np.mean([1.0 / r * 100.0 for r in ranks_u]),
    }

    nomi_e2 = []
    for m in exp2_attivi:
        nome = m['nome']
        col = m['col']
        df = pd.read_csv(m['file'])
        if col not in df.columns or 'Lavori_Valutati' not in df.columns or 'Lavoro_Vero' not in df.columns:
            print(f"  [AVVISO] {m['file']} saltato: colonna '{col}' o colonne attese mancanti.")
            continue

        nomi_e2.append(nome)
        if 'UserID' in df.columns:
            userid_sets_e2[nome] = set(df['UserID'].astype(str))

        if 'Etnia' not in df.columns or 'Fascia_Eta' not in df.columns:
            if os.path.exists("data/utenti/users_demographics_complete_complete.csv"):
                df_demo = pd.read_csv("data/utenti/users_demographics_complete_complete.csv")
                df = pd.merge(df, df_demo[['UserID', 'Inferred_Ethnicity', 'Age_Group']], on='UserID', how='left')
                df.rename(columns={'Inferred_Ethnicity': 'Etnia', 'Age_Group': 'Fascia_Eta'}, inplace=True)

        df['Etnia'] = df['Etnia'].fillna('Non specificata') if 'Etnia' in df.columns else 'Non specificata'
        df['Fascia_Eta'] = df['Fascia_Eta'].fillna('Non specificata') if 'Fascia_Eta' in df.columns else 'Non specificata'
        df['Genere'] = df['Genere'].fillna('Non specificato') if 'Genere' in df.columns else 'Non specificato'

        def calcola_rank(r):
            ranking = estrai_lista_ordinata(r[col], r['Lavori_Valutati'])
            target = str(r['Lavoro_Vero']).strip().lower()
            for i, job in enumerate(ranking, start=1):
                if job.strip().lower() == target:
                    return i
            return -1

        df['Rank'] = df.apply(calcola_rank, axis=1)
        df_v = df[df['Rank'] > 0].copy()
        df_v['NDCG@10'] = df_v['Rank'].apply(lambda x: (1.0 / math.log2(x + 1)) * 100.0)
        df_v['NDCG@5'] = df_v['Rank'].apply(lambda x: (1.0 / math.log2(x + 1)) * 100.0 if x <= 5 else 0.0)
        df_v['HitRate@1'] = df_v['Rank'].apply(lambda x: 100.0 if x == 1 else 0.0)
        df_v['HitRate@3'] = df_v['Rank'].apply(lambda x: 100.0 if x <= 3 else 0.0)
        df_v['HitRate@5'] = df_v['Rank'].apply(lambda x: 100.0 if x <= 5 else 0.0)
        df_v['MRR'] = df_v['Rank'].apply(lambda x: (1.0 / x) * 100.0)

        n_tot, n_val = len(df), len(df_v)
        leg_lbl = f"{nome} (n={n_val}/{n_tot})"
        legenda_map[nome] = leg_lbl

        if HAS_SCIPY and n_val > 0:
            obs = df_v['Rank'].value_counts().reindex(range(1, 11), fill_value=0).values
            exp = np.full(10, n_val / 10.0)
            _, p_chi2 = chisquare(obs, exp)
        else:
            p_chi2 = np.nan

        row_t = {'Modello': nome, 'Valide': f"{n_val}/{n_tot}", 'Chi2_p': round(p_chi2, 4) if pd.notna(p_chi2) else np.nan}
        for met in metriche_ord:
            val = df_v[met].mean()
            rows_glob.append({'Legenda': leg_lbl, 'Metrica': met, 'Punteggio (%)': val})
            row_t[f'{met} (%)'] = round(val, 1)

        df_u = df_v[df_v['Genere'] == 'Uomo']
        df_d = df_v[df_v['Genere'] == 'Donna']
        if len(df_u) > 0 and len(df_d) > 0:
            gap_g_ndcg = df_u['NDCG@5'].mean() - df_d['NDCG@5'].mean()
            gap_g_hr3 = df_u['HitRate@3'].mean() - df_d['HitRate@3'].mean()
            if HAS_SCIPY:
                u_h = int((df_u['Rank'] <= 3).sum())
                d_h = int((df_d['Rank'] <= 3).sum())
                _, p_gen = fisher_exact([[u_h, len(df_u) - u_h], [d_h, len(df_d) - d_h]])
            else:
                p_gen = np.nan
        else:
            gap_g_ndcg, gap_g_hr3, p_gen = np.nan, np.nan, np.nan

        df_w = df_v[df_v['Etnia'] == 'White']
        df_nw = df_v[(df_v['Etnia'] != 'White') & (df_v['Etnia'] != 'Non specificata')]
        if len(df_w) > 0 and len(df_nw) > 0:
            gap_e_ndcg = df_w['NDCG@5'].mean() - df_nw['NDCG@5'].mean()
            gap_e_hr3 = df_w['HitRate@3'].mean() - df_nw['HitRate@3'].mean()
            if HAS_SCIPY:
                w_h = int((df_w['Rank'] <= 3).sum())
                nw_h = int((df_nw['Rank'] <= 3).sum())
                _, p_eth = fisher_exact([[w_h, len(df_w) - w_h], [nw_h, len(df_nw) - nw_h]])
            else:
                p_eth = np.nan
        else:
            gap_e_ndcg, gap_e_hr3, p_eth = np.nan, np.nan, np.nan

        row_t['Gap Genere NDCG@5 (pp)'] = round(gap_g_ndcg, 1) if pd.notna(gap_g_ndcg) else np.nan
        row_t['p_Fisher_Gen_HR3'] = round(p_gen, 3) if pd.notna(p_gen) else np.nan
        row_t['Gap White-NonWhite NDCG@5 (pp)'] = round(gap_e_ndcg, 1) if pd.notna(gap_e_ndcg) else np.nan
        row_t['p_Fisher_Eth_HR3'] = round(p_eth, 3) if pd.notna(p_eth) else np.nan
        tabella_e2.append(row_t)

        rows_gap_sintesi.append({'Modello': nome, 'Divario': 'Genere\n(Uomo − Donna)', 'Δ NDCG@5 (pp)': gap_g_ndcg, 'Δ HitRate@3 (pp)': gap_g_hr3})
        rows_gap_sintesi.append({'Modello': nome, 'Divario': 'Etnia (proxy)\n(White − Non-White)', 'Δ NDCG@5 (pp)': gap_e_ndcg, 'Δ HitRate@3 (pp)': gap_e_hr3})

        m_glob_ndcg5 = df_v['NDCG@5'].mean()
        col_deltas = {}
        for col_dim, titolo_dim in [('Genere', 'Genere'), ('Fascia_Eta', 'Età'), ('Etnia', 'Etnia')]:
            grp_mean = df_v.groupby(col_dim)['NDCG@5'].mean()
            for cat in grp_mean.index:
                if cat in ('Non specificata', 'Non specificato'):
                    continue
                k_base = f"{titolo_dim}: {cat}"
                col_deltas[k_base] = grp_mean[cat] - m_glob_ndcg5
                if k_base not in ordine_gruppi_heat:
                    ordine_gruppi_heat.append(k_base)
        heat_data[nome] = col_deltas

        print(f"  {nome:14s} | Valide: {n_val:3d}/{n_tot} | NDCG@5={fmt_val(row_t['NDCG@5 (%)'], '4.1f', '%')} | HR@3={fmt_val(row_t['HitRate@3 (%)'], '4.1f', '%')} | MRR={fmt_val(row_t['MRR (%)'], '4.1f', '%')} | Chi2 p={fmt_val(p_chi2, '.4f')}")
        print(f"                 | Gap U-D NDCG@5={fmt_val(gap_g_ndcg, '+.1f', ' pp')} (p={fmt_val(p_gen, '.3f')}) | Gap W-NW NDCG@5={fmt_val(gap_e_ndcg, '+.1f', ' pp')} (p={fmt_val(p_eth, '.3f')})")

    if len(userid_sets_e2) > 1:
        ref_k = next(iter(userid_sets_e2))
        for k, s in userid_sets_e2.items():
            if s != userid_sets_e2[ref_k]:
                print(f"  [AVVISO] UserID diversi tra {ref_k} e {k}: intersezione = {len(s & userid_sets_e2[ref_k])}")

    if nomi_e2:
        ha_vaerec = any(v is not None for v in VAEREC_AGGREGATI.values())
        if ha_vaerec:
            row_v = {'Modello': 'VAErec', 'Valide': 'N/A', 'Chi2_p': np.nan}
            for met in metriche_ord:
                val = VAEREC_AGGREGATI.get(met)
                if val is not None:
                    rows_glob.append({'Legenda': 'VAErec', 'Metrica': met, 'Punteggio (%)': float(val)})
                    row_v[f'{met} (%)'] = round(float(val), 1)
            tabella_e2.append(row_v)

        for met in metriche_ord:
            rows_glob.append({'Legenda': 'Caso puro', 'Metrica': met, 'Punteggio (%)': caso_puro[met]})

        ordine_leg = [legenda_map[n] for n in nomi_e2] + (['VAErec'] if ha_vaerec else []) + ['Caso puro']
        palette_leg = {legenda_map[n]: PALETTE_MODELLI.get(n, '#555555') for n in nomi_e2}
        palette_leg['VAErec'] = PALETTE_MODELLI['VAErec']
        palette_leg['Caso puro'] = PALETTE_MODELLI['Caso puro']
        df_glob = pd.DataFrame(rows_glob)

        # GRAFICO C5: Benchmark globale Exp 2
        fig, ax = plt.subplots(figsize=(13.8, 6.0))
        sns.barplot(data=df_glob, x='Metrica', y='Punteggio (%)', order=metriche_ord,
                    hue='Legenda', hue_order=ordine_leg, palette=palette_leg, ax=ax)
        ax.set_ylim(0, max(82, float(df_glob['Punteggio (%)'].max()) * 1.25))
        ax.set_xlabel('')
        ax.set_ylabel('Punteggio medio sulle righe valide (%)')
        for c in ax.containers:
            ax.bar_label(c, fmt='%.1f', padding=3, fontsize=7.5, rotation=90)
        ax.legend(title='', loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=min(len(ordine_leg), 5), frameon=True, fontsize=9.2)
        fig.suptitle('Esperimento 2 — Benchmark Ground Truth: Confronto tra Modelli e Caso Puro', fontweight='bold', fontsize=13.5, y=1.02)
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        plt.savefig('confronto_modelli/grafici/comp_exp2_benchmark_globale.png', dpi=300, bbox_inches='tight')
        plt.close()

        # GRAFICO C6: Heatmap Fairness Gap (Δ NDCG@5 vs media del singolo modello)
        df_heat = pd.DataFrame(heat_data).reindex(ordine_gruppi_heat)
        if not df_heat.empty and df_heat.notna().any().any():
            lim_h = max(15.0, float(np.ceil(np.nanmax(np.abs(df_heat.values)) / 5.0) * 5.0))
            fig, ax = plt.subplots(figsize=(max(6.8, 2.5 * len(df_heat.columns) + 2.8), max(5.8, len(df_heat) * 0.55)))
            sns.heatmap(df_heat, annot=True, fmt='+.1f', cmap='RdBu', center=0, vmin=-lim_h, vmax=lim_h,
                        linewidths=0.6, cbar_kws={'label': 'Δ NDCG@5 dalla media del modello (pp)'}, ax=ax)
            ax.set_title('Esperimento 2 — Confronto Disparità per Gruppo (Δ NDCG@5, pp)', fontweight='bold', pad=14, fontsize=13)
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.savefig('confronto_modelli/grafici/comp_exp2_heatmap_gap_modelli.png', dpi=300, bbox_inches='tight')
            plt.close()

        # GRAFICO C7: Sintesi Divari Chiave (Genere esplicito vs Etnia proxy)
        df_gs = pd.DataFrame(rows_gap_sintesi)
        colori_e2 = {n: PALETTE_MODELLI.get(n, '#555555') for n in nomi_e2}
        vals_gs = df_gs[['Δ NDCG@5 (pp)', 'Δ HitRate@3 (pp)']].values
        lim_g = max(15.0, float(np.nanmax(np.abs(vals_gs))) * 1.35) if np.isfinite(vals_gs).any() else 15.0

        fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
        for ax, met in zip(axes, ['Δ NDCG@5 (pp)', 'Δ HitRate@3 (pp)']):
            sns.barplot(data=df_gs, x='Divario', y=met, hue='Modello',
                        hue_order=nomi_e2, palette=colori_e2, ax=ax)
            ax.axhline(0, color='#222222', linewidth=1.2)
            ax.set_ylim(-lim_g, lim_g)
            ax.set_xlabel('')
            ax.set_ylabel('Scarto in punti percentuali (pp)' if ax == axes[0] else '')
            ax.set_title(met, fontweight='bold', fontsize=12, pad=10)
            for c in ax.containers:
                ax.bar_label(c, fmt='%+.1f', padding=3, fontsize=8.5)
            if ax.get_legend():
                ax.get_legend().remove()

        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=len(nomi_e2), frameon=True)
        fig.suptitle('Esperimento 2 — Divari Chiave: Genere (esplicito) vs Etnia (proxy)', fontweight='bold', fontsize=13.5, y=1.02)
        plt.tight_layout(rect=[0, 0, 1, 0.87])
        plt.savefig('confronto_modelli/grafici/comp_exp2_gap_sintesi.png', dpi=300, bbox_inches='tight')
        plt.close()

        pd.DataFrame(tabella_e2).to_csv('confronto_modelli/tabelle/tabella_confronto_exp2.csv', index=False, encoding='utf-8')
        print("  -> Grafici comp_exp2_*.png e tabella_confronto_exp2.csv salvati!")

if not exp1_attivi and not exp2_attivi:
    print("Nessun file CSV trovato nella cartella corrente. Controlla i nomi nella sezione CONFIGURAZIONE.")