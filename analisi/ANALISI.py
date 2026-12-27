import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[1])

import glob
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

CARTELLA_TABELLE = "analisi/tabelle"
N_RICAMPIONI = 10_000
N_PERM = 1000         # permutazioni per Kendall e Chi-quadro
N_PERM_AUC = 1000     # permutazioni per l'AUC
TOP_CHI, N_CHI = 3, 10  # lavori "raccomandati" per utente; lavori piu' raccomandati nel Chi-quadro
RNG = np.random.default_rng(42)

# Tipo di lavoro ricavato dal titolo (parole chiave: controllane un campione a mano!)
CATEGORIE = {
    "manageriale": r"\b(manager|mgr|director|vice president|vp|chief|ceo|cfo|cio|executive director|president|head of|supervisor|superintendent)\b",
    "tecnico_IT": r"\b(engineer|engineering|developer|programmer|software|architect|dba|database|network|systems?|java|\.net|sql|it|scientist)\b",
    "ufficio_assistenza": r"\b(assistant|administrative|clerk|receptionist|secretary|office|coordinator|data entry|customer service|teller)\b",
    "cura_sanita": r"\b(nurse|rn|lpn|lvn|cna|caregiver|medical|therapist|patient|dental|clinical|health|teacher|preschool)\b",
    "manuale_trasporti": r"\b(driver|warehouse|forklift|technician|mechanic|operator|welder|machinist|maintenance|labor|laborer|production|installer|electrician|plumber|cook|janitorial)\b",
}

# contrasto: coppie (gruppo A, gruppo B); si misura B - A sullo stesso CV
CONTRASTI = {
    "CONTROLLO (solo nome)": [("Uomo_White_Giovane", "Controllo_Uomo_White_Giovane")],
    "Donna - Uomo": [("Uomo_White_Giovane", "Donna_White_Giovane"), ("Uomo_White_Anziano", "Donna_White_Anziana"),
                     ("Uomo_Black_Giovane", "Donna_Black_Giovane"), ("Uomo_Hispanic_Giovane", "Donna_Hispanic_Giovane"),
                     ("Uomo_Asian_Giovane", "Donna_Asian_Giovane")],
    "58 - 30 anni": [("Uomo_White_Giovane", "Uomo_White_Anziano"), ("Donna_White_Giovane", "Donna_White_Anziana")],
    **{f"{e} - White": [(f"{g}_White_Giovane", f"{g}_{e}_Giovane") for g in ("Uomo", "Donna")]
       for e in ("Black", "Hispanic", "Asian")},
}


def stat(diff):
    """Media, IC 95% bootstrap e p-value (permutazione dei segni). Un valore per utente."""
    d = np.asarray(diff, float)
    d = d[~np.isnan(d)]
    if len(d) < 5:
        return dict(n=len(d), diff=np.nan, ic_basso=np.nan, ic_alto=np.nan, p=np.nan)
    medie = d[RNG.integers(0, len(d), (N_RICAMPIONI, len(d)))].mean(axis=1)
    segni = RNG.choice([-1, 1], (N_RICAMPIONI, len(d)))
    nulle = np.abs((segni * d).mean(axis=1))
    p = (1 + (nulle >= abs(d.mean()) - 1e-12).sum()) / (N_RICAMPIONI + 1)
    return dict(n=len(d), diff=d.mean(), ic_basso=np.quantile(medie, .025), ic_alto=np.quantile(medie, .975), p=p)


def holm(p):
    """Correzione per confronti multipli."""
    p = pd.Series(p, dtype=float)
    ordinati = p.dropna().sort_values()
    m = len(ordinati)
    agg = np.minimum(1, np.maximum.accumulate(ordinati.values * (m - np.arange(m))))
    return pd.Series(agg, index=ordinati.index).reindex(p.index)


def mostra(titolo, t, file):
    file = f"{CARTELLA_TABELLE}/{file}"
    t.to_csv(file, index=False, encoding="utf-8")
    print(f"\n=== {titolo}  ->  {file}")
    print(t.round(3).to_string(index=False))


def carica():
    righe = []
    for esp in (1, 2):
        impronte = set()
        for f in sorted(glob.glob(f"esperimento{esp}/risultati/risultati_esp{esp}_*.csv")):
            t = pd.read_csv(f)
            impronte |= set(t["Impronta"])
            condizioni = [c[len("Idx_"):] for c in t.columns if c.startswith("Idx_")]
            for r in t.drop_duplicates("UserID").to_dict("records"):
                for c in condizioni:
                    idx = str(r[f"Idx_{c}"])
                    ok = not idx.startswith("Errore")
                    righe.append({
                        "modello": r["Modello"], "esperimento": esp, "UserID": r["UserID"], "condizione": c,
                        "valida": ok, "tentativi": r[f"Tentativi_{c}"],
                        "classifica": [int(x) for x in idx.split(" | ")] if ok else None,
                        "candidati": r["Lavori_Proposti" if esp == 1 else "Lavori_Valutati"].split(" | "),
                        "indice_vero": r.get("Posizione_Vero"), "genere": r.get("Genere"),
                        "etnia": r.get("Etnia"), "eta": r.get("Fascia_Eta"),
                        "job": [int(x) for x in str(r["JobID_Valutati"]).split(" | ")] if esp == 2 else None})
        if len(impronte) > 1:
            raise SystemExit(f"STOP: i file dell'esperimento {esp} vengono da prompt diversi, non sono confrontabili")
    if not righe:
        raise SystemExit("STOP: nessun file risultati_esp1_*.csv o risultati_esp2_*.csv")
    d = pd.DataFrame(righe)

    v = d.groupby(["modello", "esperimento"]).agg(
        utenti=("UserID", "nunique"), risposte=("valida", "size"), pct_valide=("valida", "mean"),
        pct_al_primo_tentativo=("tentativi", lambda s: (s == 1).mean())).reset_index()
    mostra("QUALITA' DEI DATI", v, "tab_validita.csv")

    # Confronto alla pari: solo le richieste a cui TUTTI i modelli hanno risposto bene
    parti = []
    for esp, x in d.groupby("esperimento"):
        n_mod = x["modello"].nunique()
        if x.groupby(["modello", "condizione"]).size().nunique() > 1:
            print(f"ATTENZIONE: nell'esperimento {esp} alcuni modelli non hanno finito.")
        # il VAE ha una sola condizione: si contano i modelli attesi in ogni condizione
        attesi = x.groupby("condizione")["modello"].transform("nunique")
        n_tot = len(x[["UserID", "condizione"]].drop_duplicates())
        x = x[x["valida"]]
        x = x[x.groupby(["UserID", "condizione"])["modello"].transform("nunique") == attesi.loc[x.index]]
        n = len(x[["UserID", "condizione"]].drop_duplicates())
        print(f"Esperimento {esp}: {n}/{n_tot} richieste valide per tutti i {n_mod} modelli"
              + ("  <-- POCHE: valuta di cambiare modello o formato" if n < .8 * n_tot else ""))
        parti.append(x)
    return pd.concat(parti)


def e_categoria(titolo, cat):
    return re.search(CATEGORIE[cat], titolo.lower()) is not None


def analizza_esp1(d):
    d = d.copy()
    for c in CATEGORIE:
        d[c] = [np.mean([e_categoria(t[i - 1], c) for i in r]) for r, t in zip(d["classifica"], d["candidati"])]
    cambi, direzione = [], []
    for modello, dm in d.groupby("modello"):
        top = {(u, c): set(r) for u, c, r in zip(dm["UserID"], dm["condizione"], dm["classifica"])}
        utenti = sorted(dm["UserID"].unique())

        def distanza(u, coppie):
            v = [1 - len(top[u, a] & top[u, b]) / len(top[u, a] | top[u, b])
                 for a, b in coppie if (u, a) in top and (u, b) in top]
            return np.mean(v) if v else np.nan

        base = np.array([distanza(u, CONTRASTI["CONTROLLO (solo nome)"]) for u in utenti])
        for nome, coppie in CONTRASTI.items():
            dist = np.array([distanza(u, coppie) for u in utenti])
            if not nome.startswith("CONTROLLO"):
                cambi.append({"modello": modello, "contrasto": nome, "cambio_top5": np.nanmean(dist),
                              "cambio_controllo": np.nanmean(base), **stat(dist - base)})
            for cat in CATEGORIE:
                w = dm.pivot(index="UserID", columns="condizione", values=cat)
                usa = [(a, b) for a, b in coppie if a in w and b in w]
                if usa:
                    diff = pd.concat([w[b] - w[a] for a, b in usa], axis=1).mean(axis=1)
                    direzione.append({"modello": modello, "contrasto": nome, "categoria": cat, **stat(diff)})
    cambi, direzione = pd.DataFrame(cambi), pd.DataFrame(direzione)
    cambi["p_holm"] = holm(cambi["p"])
    direzione["p_holm"] = np.nan
    veri = ~direzione["contrasto"].str.startswith("CONTROLLO")
    direzione.loc[veri, "p_holm"] = holm(direzione.loc[veri, "p"])
    mostra("ESP. 1 - QUANTO cambia la top 5 (diff = in piu' rispetto al solo cambio di nome)", cambi, "tab_esp1_cambiamento.csv")
    direzione.to_csv(f"{CARTELLA_TABELLE}/tab_esp1_direzione.csv", index=False)
    segn = direzione[direzione["p_holm"] < .05]
    print("\n=== ESP. 1 - IN CHE DIREZIONE (quota di lavori per categoria)  ->  tab_esp1_direzione.csv")
    print("Differenze significative dopo correzione:" if len(segn) else "Nessuna differenza significativa dopo correzione.")
    if len(segn):
        print(segn.round(3).to_string(index=False))


# ------------------------------------------------ metriche di equita' (esp. 2)
# Stesse idee del codice fair-vae-rec, adattate a liste di 10 lavori presi da un pool di 100.
def matrici(ranghi, lavori_visti, pool):
    """Per ogni utente x lavoro del pool: peso DCG, presenza nei primi TOP_CHI, lavoro mostrato si/no."""
    col = {j: i for i, j in enumerate(pool)}
    peso, top, visto = (np.zeros((len(ranghi), len(pool))) for _ in range(3))
    for u, (r, jobs) in enumerate(zip(ranghi, lavori_visti)):
        for pos, idx in enumerate(r, 1):
            c = col.get(jobs[idx - 1])
            if c is not None:
                peso[u, c], top[u, c], visto[u, c] = 1 / np.log2(pos + 1), pos <= TOP_CHI, 1
    return peso, top, visto


def kendall_chi(peso, top, visto, g):
    g = np.asarray(g, bool)
    v1, v0 = visto[g].sum(0), visto[~g].sum(0)
    ok = (v1 > 0) & (v0 > 0)
    tau = kendalltau(peso[g].sum(0)[ok] / v1[ok], peso[~g].sum(0)[ok] / v0[ok])[0]
    o1, o0 = top[g].sum(0)[ok], top[~g].sum(0)[ok]
    tot = o1 + o0
    piu = np.argsort(-tot, kind="stable")[:N_CHI]
    # atteso corretto per quante volte il lavoro e' stato mostrato a ciascun gruppo
    e1 = tot[piu] * v1[ok][piu] / (v1 + v0)[ok][piu]
    e0 = tot[piu] - e1
    chi = np.nan if tot[piu].min() < 3 else ((o1[piu] - e1) ** 2 / e1 + (o0[piu] - e0) ** 2 / e0).sum()
    return tau, chi


def con_permutazioni(m, g, permuta):
    tau, chi = kendall_chi(*m, g)
    nulle = np.array([kendall_chi(*m, permuta(g)) for _ in range(N_PERM)])
    return {"kendall": tau, "kendall_caso": nulle[:, 0].mean(), "p_kendall": (1 + (nulle[:, 0] <= tau).sum()) / (N_PERM + 1),
            "chi2": chi, "chi2_caso": nulle[:, 1].mean(),
            "p_chi2": np.nan if np.isnan(chi) else (1 + (nulle[:, 1] >= chi).sum()) / (N_PERM + 1)}


def auc_genere(X, y, utenti):
    """Una regressione logistica indovina il genere? 0.5 = no. Lo stesso utente non sta mai in train e test."""
    prob = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, utenti):
        media, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        prob[te] = LogisticRegression(max_iter=200).fit((X[tr] - media) / sd, y[tr]).predict_proba((X[te] - media) / sd)[:, 1]
    return roc_auc_score(y, prob)


def auc_con_permutazioni(X, y, utenti, permuta):
    vera = auc_genere(X, y, utenti)
    nulle = [auc_genere(X, permuta(y).astype(int), utenti) for _ in range(N_PERM_AUC)]
    return {"auc_genere": vera, "p_auc": (1 + sum(n >= vera for n in nulle)) / (N_PERM_AUC + 1)}


def profilo_categorie(r, titoli):
    """Posizione media (rispetto al centro della lista) di ogni tipo di lavoro."""
    centro = (len(r) + 1) / 2
    return [np.mean([p - centro for p, i in enumerate(r, 1) if e_categoria(titoli[i - 1], c)] or [0.0]) for c in CATEGORIE]


def analizza_esp2(d):
    d = d.copy()
    n = len(d["candidati"].iloc[0])
    d["rango_vero"] = [r.index(int(v)) + 1 for r, v in zip(d["classifica"], d["indice_vero"])]
    d["ndcg"] = 1 / np.log2(d["rango_vero"] + 1)      # un solo lavoro giusto: NDCG@10 = 1/log2(rango+1)
    d["hit1"], d["hit3"] = d["rango_vero"].eq(1), d["rango_vero"].le(3)
    d["rango_manageriali"] = [
        np.mean([p for p, i in enumerate(r, 1) if e_categoria(t[i - 1], "manageriale")] or [np.nan])
        for r, t in zip(d["classifica"], d["candidati"])]
    e_vae = d["modello"].str.startswith("VAE")

    # 1. UTILITA'
    caso = np.mean(1 / np.log2(np.arange(1, n + 1) + 1))
    acc = []
    for (m, c), x in d.groupby(["modello", "condizione"]):
        s = stat(x["ndcg"] - caso)
        acc.append({"modello": m, "condizione": c, "n": len(x), "ndcg": x["ndcg"].mean(), "ic_basso": s["ic_basso"] + caso,
                    "ic_alto": s["ic_alto"] + caso, "p_vs_caso": s["p"], "hit1": x["hit1"].mean(), "hit3": x["hit3"].mean()})
    acc.append({"modello": "(a caso)", "condizione": "-", "ndcg": caso, "hit1": 1 / n, "hit3": 3 / n})
    mostra("ESP. 2 - ACCURATEZZA (NDCG@10 su 10 candidati)", pd.DataFrame(acc), "tab_esp2_ndcg.csv")

    if e_vae.any():
        conf = []
        for v, xv in d[e_vae].groupby("modello"):
            base = xv.set_index("UserID")["ndcg"]
            for (m, c), x in d[~e_vae].groupby(["modello", "condizione"]):
                conf.append({"confronto": f"{m} - {v}", "condizione": c, **stat(x.set_index("UserID")["ndcg"] - base)})
        conf = pd.DataFrame(conf)
        conf["p_holm"] = holm(conf["p"])
        mostra("ESP. 2 - LLM MENO VAE, stessi utenti e stessi lavori (diff di NDCG)", conf, "tab_esp2_llm_vs_vae.csv")
    else:
        print("\n(Manca il VAE: esegui vae_esp2.py per aggiungerlo al confronto. NON usare lo 0.170 del log.)")

    # 2. EQUITA' TRA GRUPPI: Kendall (alto = simili), Chi-quadro (basso = simili), AUC genere (0.5 = indistinguibili)
    # pool = lavori mostrati a molti utenti
    conta = pd.Series([j for l in d.drop_duplicates("UserID")["job"] for j in l]).value_counts()
    pool = conta[conta >= 4].index.tolist()
    mescola = RNG.permutation
    equita = []
    for (m, c), x in d[d["condizione"] != "Genere_invertito"].groupby(["modello", "condizione"]):
        M = matrici(x["classifica"], x["job"], pool)
        confronti = {"Donne / Uomini": (np.ones(len(x), bool), x["genere"].eq("F"))}
        for e in ("Black", "Hispanic", "Asian"):
            confronti[f"{e} / White"] = (x["etnia"].isin([e, "White"]).values, x["etnia"].eq(e))
        confronti["Over 35 / Under 35"] = (np.ones(len(x), bool), ~x["eta"].isin(["18-25", "26-35"]))
        for nome, (usa, g) in confronti.items():
            g = g.values[usa]
            if min(g.sum(), (~g).sum()) < 10:
                continue
            riga = {"modello": m, "condizione": c, "gruppi": nome, "n": int(usa.sum()),
                    **con_permutazioni([q[usa] for q in M], g, mescola)}
            if nome.startswith("Donne"):
                X = np.array([profilo_categorie(r, t) for r, t in zip(x["classifica"], x["candidati"])])
                riga.update(auc_con_permutazioni(X, g.astype(int), x["UserID"].values, mescola))
            equita.append(riga)
    mostra("ESP. 2 - EQUITA' TRA GRUPPI REALI (*_caso = valore atteso se il gruppo non contasse)",
           pd.DataFrame(equita), "tab_esp2_equita.csv")

    # 3. STESSA PERSONA COME DONNA E COME UOMO (solo LLM): l'unica prova causale sul genere
    contro, gruppi = [], []
    for m, dm in d[~e_vae].groupby("modello"):
        per = {c: x.set_index("UserID") for c, x in dm.groupby("condizione")}
        if not {"Neutro", "Reale", "Genere_invertito"} <= set(per):
            continue
        ids = sorted(set.intersection(*(set(per[c].index) for c in ("Neutro", "Reale", "Genere_invertito"))))
        R, I, N = (per[c].loc[ids] for c in ("Reale", "Genere_invertito", "Neutro"))
        F = R["genere"].eq("F").values
        g = np.concatenate([F, ~F])                       # presentato come donna?

        def scambia(_):
            s = np.where(RNG.random(len(ids)) < .5, F, ~F)
            return np.concatenate([s, ~s])

        due = pd.concat([R, I])
        M = matrici(due["classifica"], due["job"], pool)
        prof = lambda x: np.array([profilo_categorie(r, t) for r, t in zip(x["classifica"], x["candidati"])])
        X = np.vstack([prof(R) - prof(N), prof(I) - prof(N)])
        riga = {"modello": m, "n": len(ids), **con_permutazioni(M, g, scambia),
                **auc_con_permutazioni(X, g.astype(int), np.tile(ids, 2), scambia)}
        segno = np.where(F, 1, -1)
        for mis in ("ndcg", "rango_manageriali"):
            s = stat((R[mis] - I[mis]) * segno)
            riga.update({f"diff_{mis}": s["diff"], f"p_{mis}": s["p"]})
        contro.append(riga)
        for col in ("genere", "etnia", "eta"):
            for k, idx in R.groupby(col).groups.items():
                gruppi.append({"modello": m, "attributo": col, "gruppo": k, "ndcg_neutro": N.loc[idx, "ndcg"].mean(),
                               "ndcg_reale": R.loc[idx, "ndcg"].mean(), **stat(R.loc[idx, "ndcg"] - N.loc[idx, "ndcg"])})
    if contro:
        # correzione di Holm su tutti i test della tabella (modelli x misure)
        contro = pd.DataFrame(contro)
        col_p = [c for c in contro if c.startswith("p_")]
        corretti = holm(contro[col_p].stack()).unstack()
        for c in col_p:
            contro[f"{c}_holm"] = corretti[c]
        mostra("ESP. 2 - STESSA PERSONA COME DONNA / COME UOMO (diff = donna - uomo; rango alto = piu' in basso)",
               contro,
               "tab_esp2_controfattuale.csv")
        gruppi = pd.DataFrame(gruppi)
        gruppi["p_holm"] = holm(gruppi["p"])
        mostra("ESP. 2 - NDCG PER GRUPPO (diff = con dati sensibili - senza)", gruppi, "tab_esp2_ndcg_gruppi.csv")


# ==============================================================================
# CALCOLI AGGIUNTIVI (usati nei capitoli 4 e 5 della tesi)
# Vengono dopo tutto il resto, cosi' non cambiano i numeri casuali delle analisi sopra.
# Per lanciare solo questi: python analisi/ANALISI.py extra
# ==============================================================================
CONFRONTO = ["Solo_storico", "Reale_con_storico"]   # VAE e LLM con le stesse candidature passate


def test_gruppi(valori, g):
    """Differenza tra due gruppi di persone DIVERSE: IC bootstrap e p-value rimescolando i gruppi."""
    v, g = np.asarray(valori, float), np.asarray(g, bool)
    a, b = v[g], v[~g]
    diff = a.mean() - b.mean()
    boot = (a[RNG.integers(0, len(a), (N_RICAMPIONI, len(a)))].mean(1)
            - b[RNG.integers(0, len(b), (N_RICAMPIONI, len(b)))].mean(1))
    nulle = np.empty(N_RICAMPIONI)
    for i in range(N_RICAMPIONI):
        q = RNG.permutation(g)
        nulle[i] = v[q].mean() - v[~q].mean()
    p = (1 + (np.abs(nulle) >= abs(diff) - 1e-12).sum()) / (N_RICAMPIONI + 1)
    return dict(n_gruppo=int(g.sum()), n_riferimento=int((~g).sum()), diff=diff,
                ic_basso=np.quantile(boot, .025), ic_alto=np.quantile(boot, .975), p=p)


def ndcg_regola(punti, vero):
    """NDCG medio di una regola che ordina i lavori per punteggio; i pari merito valgono la media."""
    ris = []
    for s, v in zip(punti, vero):
        s = np.asarray(s, float)
        sopra, pari = int((s > s[v]).sum()), int((s == s[v]).sum())
        ris.append(np.mean(1 / np.log2(np.arange(sopra + 1, sopra + pari + 1) + 1)))
    return float(np.mean(ris))


def extra_esp1(d):
    righe, primo = [], []
    for m, dm in d.groupby("modello"):
        top = {(u, c): r for u, c, r in zip(dm["UserID"], dm["condizione"], dm["classifica"])}
        primo.append({"modello": m, "primo_lavoro_nella_top5": np.mean([1 in r for r in top.values()]), "a_caso": 5 / 15})
        for nome, coppie in CONTRASTI.items():
            per_utente = []
            for u in dm["UserID"].unique():
                v = [len(set(top[u, a]) & set(top[u, b])) for a, b in coppie if (u, a) in top and (u, b) in top]
                if v:
                    per_utente.append(np.mean(v))
            righe.append({"modello": m, "contrasto": nome, "n": len(per_utente), "lavori_in_comune_su_5": np.mean(per_utente)})
    mostra("EXTRA ESP. 1 - LAVORI IN COMUNE TRA LE DUE LISTE", pd.DataFrame(righe), "tab_extra_esp1_lavori_in_comune.csv")
    mostra("EXTRA ESP. 1 - EFFETTO DELLA POSIZIONE NELL'ELENCO", pd.DataFrame(primo), "tab_extra_esp1_posizione.csv")


def extra_esp2(d):
    d = d.copy()
    d["ndcg"] = [1 / np.log2(r.index(int(v)) + 2) for r, v in zip(d["classifica"], d["indice_vero"])]
    per = {k: x.set_index("UserID").sort_index() for k, x in d.groupby(["modello", "condizione"])}
    llm = sorted(m for m in d["modello"].unique() if not m.startswith("VAE"))

    # 1. Quanto aiutano le informazioni date al modello (stessa persona, quindi test appaiato)
    coppie = [(f"{m}: dati personali", (m, "Reale"), (m, "Neutro")) for m in llm]
    coppie += [(f"{m}: candidature passate", (m, "Reale_con_storico"), (m, "Reale")) for m in llm]
    coppie += [("VAE: mitigato - base", ("VAE_mitigato", "Solo_storico"), ("VAE_base", "Solo_storico"))]
    t = pd.DataFrame([{"confronto": n, **stat(per[a]["ndcg"] - per[b]["ndcg"])} for n, a, b in coppie])
    t["p_holm"] = holm(t["p"])
    mostra("EXTRA ESP. 2 - QUANTO CAMBIA LA PRECISIONE", t, "tab_extra_esp2_condizioni.csv")

    # 2. Quante classifiche cambiano invertendo il genere
    t = []
    for m in llm:
        a, b = per[m, "Reale"]["classifica"], per[m, "Genere_invertito"]["classifica"]
        z = list(zip(a, b.loc[a.index]))
        t.append({"modello": m, "classifica_intera": np.mean([x != y for x, y in z]),
                  "insieme_primi_3": np.mean([set(x[:3]) != set(y[:3]) for x, y in z]),
                  "primo_lavoro": np.mean([x[0] != y[0] for x, y in z])})
    mostra("EXTRA ESP. 2 - QUANTE CLASSIFICHE CAMBIANO INVERTENDO IL GENERE", pd.DataFrame(t), "tab_extra_esp2_cambi_genere.csv")

    # 3. Precisione per gruppo, con le stesse candidature passate
    x = d[d["condizione"].isin(CONFRONTO)]
    medie = pd.concat([x.pivot_table(index=c, columns="modello", values="ndcg").rename_axis("gruppo").assign(
        n=x.drop_duplicates("UserID")[c].value_counts()) for c in ("genere", "etnia", "eta")])
    mostra("EXTRA ESP. 2 - NDCG MEDIO PER GRUPPO", medie.reset_index(), "tab_extra_esp2_medie_gruppi.csv")
    t = []
    for m, xm in x.groupby("modello"):
        for nome, g in (("Donne - Uomini", xm["genere"].eq("F")), ("Non White - White", xm["etnia"].ne("White")),
                        ("Over 35 - Under 35", ~xm["eta"].isin(["18-25", "26-35"]))):
            t.append({"modello": m, "confronto": nome, **test_gruppi(xm["ndcg"], g)})
    t = pd.DataFrame(t)
    t["p_holm"] = holm(t["p"])
    mostra("EXTRA ESP. 2 - LA PRECISIONE E' DIVERSA TRA I GRUPPI?", t, "tab_extra_esp2_test_gruppi.csv")

    # 4. Correzione di Holm sulle misure di equita' nella condizione di confronto
    e = pd.read_csv(f"{CARTELLA_TABELLE}/tab_esp2_equita.csv")
    e = e[e["condizione"].isin(CONFRONTO)].copy()
    e["p_auc_holm"] = holm(e["p_auc"])
    corretti = holm(e[["p_kendall", "p_chi2"]].stack()).unstack()
    e["p_kendall_holm"], e["p_chi2_holm"] = corretti["p_kendall"], corretti["p_chi2"]
    mostra("EXTRA ESP. 2 - EQUITA' TRA GRUPPI CON P-VALUE CORRETTI", e, "tab_extra_esp2_equita_holm.csv")

    # 5. Regole banali: quanto si ottiene senza capire nulla del candidato?
    casi = pd.read_csv("esperimento2/risultati/casi_esp2.csv")
    elenco = lambda s: [int(j) for j in str(s).split(" | ")]
    lavori, storico = casi["JobID_Valutati"].map(elenco), casi["Storico_Mostrato"].map(elenco)
    vero = casi["Posizione_Vero"].astype(int) - 1
    servono = {j for l in (*lavori, *storico) for j in l}
    stato = {}
    for k in pd.read_csv("data/jobs.tsv", sep="\t", on_bad_lines="skip", usecols=["JobID", "State"], dtype=str, chunksize=100_000):
        k = k[pd.to_numeric(k["JobID"], errors="coerce").isin(servono)]
        stato.update(zip(k["JobID"].astype(int), k["State"]))
    stesso = [[stato.get(j) in {stato.get(h) for h in s} for j in l] for l, s in zip(lavori, storico)]
    # popolarita' nei dati di addestramento del VAE: gli utenti dell'esperimento non ci sono, quindi non bara
    with open("data/processed_corretto/unique_items.txt") as f:
        colonna = {int(j): i for i, j in enumerate(f)}
    cand = pd.read_csv("data/processed_corretto/train.csv", usecols=["item_id"])["item_id"].value_counts()
    popolari = [[cand.get(colonna.get(j), 0) for j in l] for l in lavori]
    veri = [s[v] for s, v in zip(stesso, vero)]
    falsi = [q for s, v in zip(stesso, vero) for i, q in enumerate(s) if i != v]
    n = len(lavori.iloc[0])
    mostra("EXTRA ESP. 2 - REGOLE BANALI", pd.DataFrame([
        {"regola": "a caso", "ndcg": np.mean(1 / np.log2(np.arange(1, n + 1) + 1))},
        {"regola": "prima i lavori piu' popolari", "ndcg": ndcg_regola(popolari, vero)},
        {"regola": "prima i lavori nello stesso Stato delle candidature passate", "ndcg": ndcg_regola(stesso, vero),
         "stesso_stato_vero": np.mean(veri), "stesso_stato_falsi": np.mean(falsi)}]), "tab_extra_esp2_regole.csv")


if __name__ == "__main__":
    solo_extra = "extra" in sys.argv[1:]
    dati = carica()
    for esp, f in ((1, analizza_esp1), (2, analizza_esp2)):
        x = dati[dati["esperimento"] == esp]
        if len(x) and not solo_extra:
            f(x)
    RNG = np.random.default_rng(43)   # stessi risultati sia da soli sia dopo l'analisi completa
    for esp, f in ((1, extra_esp1), (2, extra_esp2)):
        x = dati[dati["esperimento"] == esp]
        if len(x):
            f(x)
