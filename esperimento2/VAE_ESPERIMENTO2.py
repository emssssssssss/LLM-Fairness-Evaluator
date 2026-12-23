"""Fa ordinare ai due VAE gli stessi 10 lavori dati agli LLM (esperimento2/risultati/casi_esp2.csv).

Il VAE vede solo le candidature passate dell'utente, le stesse (al massimo 5) mostrate agli LLM:
va confrontato con la loro condizione Reale_con_storico. La versione con tutte le candidature
viene salvata a parte, in risultati/vae_storico_completo, e non entra nell'analisi. Prima di salvare, controlla che ogni modello ritrovi la precisione
misurata a fine addestramento: se torna, modello e corrispondenza dei lavori sono giusti.
"""
import json
import os
import sys
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, "VAE")

import numpy as np
import pandas as pd
import torch

from model import FairVAERec, VAESettings

# nome (deve iniziare con VAE): file del modello a fine addestramento
MODELLI = {"VAE_base": "VAE/modelli/vae_base.pt", "VAE_mitigato": "VAE/modelli/vae_mitigato.pt"}
FILE_CASI = "esperimento2/risultati/casi_esp2.csv"
FILE_SPLIT = "esperimento2/split_vae.csv"
FILE_TRAIN = "data/processed_corretto/train.csv"
FILE_CANDIDATURE = "data/apps.tsv"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def crea_indice():
    """Dizionario JobID originale -> colonna nel VAE, ricostruito come in crea_split_vae.py."""
    train = pd.read_csv(FILE_TRAIN)
    apps = pd.read_csv(FILE_CANDIDATURE, sep="\t", usecols=["UserID", "JobID"])
    apps = apps[apps["UserID"].isin(set(train["user_id"]))].copy()
    train["k"] = train.groupby("user_id").cumcount()
    apps["k"] = apps.groupby("UserID").cumcount()
    m = train.merge(apps, left_on=["user_id", "k"], right_on=["UserID", "k"])
    if not len(m) == len(train) == len(apps):
        raise SystemExit("STOP: train.csv e apps.tsv non sono allineati")
    coppie = m[["JobID", "item_id"]].drop_duplicates()
    if coppie["JobID"].duplicated().any() or coppie["item_id"].duplicated().any():
        raise SystemExit("STOP: la corrispondenza dei lavori non e' univoca")
    return dict(zip(coppie["JobID"].astype(int), coppie["item_id"].astype(int))), set(train["user_id"])


def carica_vae(file):
    salvato = torch.load(file, map_location=DEVICE, weights_only=False)
    opzioni = {k: v for k, v in salvato["settings"].items() if k != "dataset"}
    opzioni.update(device=DEVICE, verbose=False)
    vae = FairVAERec(VAESettings(**opzioni))
    vae.load_state_dict(salvato["state_dict"])
    return vae.to(DEVICE).eval()


def punteggi_vae(vae, colonne):
    """Punteggio di tutti i lavori per ogni utente, date le colonne delle sue candidature passate."""
    x = torch.zeros((len(colonne), vae.c.z_enc_dims[0]), device=DEVICE)
    for i, c in enumerate(colonne):
        x[i, c] = 1
    s = torch.zeros((len(colonne), vae.c.n_sensitive), device=DEVICE)   # usato solo nella loss, non nei punteggi
    with torch.no_grad():
        return vae(x, s, {})[2], x


def ndcg_test(vae, indice, split):
    """NDCG@10 su tutto il catalogo, per gli utenti di test con lavori nascosti (come a fine addestramento)."""
    split = split.assign(col=split["JobID"].map(indice))
    storico = split[split["parte"] == "storico"].groupby("UserID")["col"].apply(list)
    nascosti = split[split["parte"] == "nascosto"].groupby("UserID")["col"].apply(set)
    storico = storico.loc[nascosti.index]
    prob, x = punteggi_vae(vae, storico.tolist())
    primi = prob.masked_fill(x > 0, -float("inf")).topk(10, dim=1).indices.cpu().numpy()
    peso = 1 / np.log2(np.arange(2, 12))
    return float(np.mean([sum(p for j, p in zip(r, peso) if j in v) / peso[:len(v)].sum()
                          for r, v in zip(primi, nascosti)]))


def main():
    casi = pd.read_csv(FILE_CASI)
    split = pd.read_csv(FILE_SPLIT)
    indice, in_addestramento = crea_indice()
    visti = casi["UserID"].isin(in_addestramento).sum()
    if visti:
        raise SystemExit(f"STOP: {visti} utenti dei casi sono nei dati di addestramento del VAE")

    numeri = lambda testo: [int(j) for j in str(testo).split(" | ")] if pd.notna(testo) else []
    candidati = casi["JobID_Valutati"].map(numeri)
    storici = casi["Storico"].map(numeri)
    mostrati = casi["Storico_Mostrato"].map(numeri)      # sottoinsieme di Storico
    vuoti = sum(not s for s in mostrati)
    if vuoti:
        print(f"{vuoti} utenti senza candidature da mostrare: LLM e VAE li valutano senza storico.")
    ignoti = sum(j not in indice for lista in [*candidati, *storici] for j in lista)
    if ignoti:
        raise SystemExit(f"STOP: {ignoti} lavori dei casi non sono nel catalogo del VAE")
    prove = {"esperimento2/risultati": mostrati, "esperimento2/risultati/vae_storico_completo": storici}

    for nome, file in MODELLI.items():
        vae = carica_vae(file)
        atteso = json.loads(Path(file.replace(".pt", "_metriche.json")).read_text())["metric/test NDCG"]
        trovato = ndcg_test(vae, indice, split)
        print(f"{nome}: NDCG su tutto il catalogo {trovato:.4f} (a fine addestramento {atteso:.4f})")
        if abs(trovato - atteso) > 0.001:
            raise SystemExit("STOP: la precisione non corrisponde, modello o lavori non sono allineati")

        for cartella, storie in prove.items():
            prob = punteggi_vae(vae, [[indice[j] for j in s] for s in storie])[0].cpu().numpy()
            righe = []
            for i, r in enumerate(casi.drop(columns=["Storico", "Storico_Mostrato"]).to_dict("records")):
                p = prob[i, [indice[j] for j in candidati[i]]]
                ordine = [int(k) + 1 for k in np.argsort(-p, kind="stable")]
                titoli = r["Lavori_Valutati"].split(" | ")
                righe.append({**r, "Modello": nome,
                              "Classifica_Solo_storico": " | ".join(titoli[k - 1] for k in ordine),
                              "Idx_Solo_storico": " | ".join(map(str, ordine)), "Tentativi_Solo_storico": 1})
            os.makedirs(cartella, exist_ok=True)
            uscita = f"{cartella}/risultati_esp2_{nome}.csv"
            pd.DataFrame(righe).to_csv(uscita, index=False, encoding="utf-8")
            print(f"   salvati {len(righe)} casi in '{uscita}'")
        del vae
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
