"""Crea esperimento2/split_vae.csv: utenti di test del VAE con i JobID originali di Kaggle.

Il VAE rinumera i lavori senza salvare la mappa. Qui si ricostruisce: train.csv conserva,
per ogni utente, tutte le sue candidature nello stesso ordine di apps.tsv.
"""
import os
from pathlib import Path

import pandas as pd

os.chdir(Path(__file__).resolve().parents[1])
PROCESSATI = "data/processed"
OUTPUT = "esperimento2/split_vae.csv"


def verifica(condizione, messaggio):
    if not condizione:
        raise SystemExit(f"STOP: {messaggio}")


def main():
    apps = pd.read_csv("data/apps.tsv", sep="\t", usecols=["UserID", "JobID"])
    train = pd.read_csv(f"{PROCESSATI}/train.csv")
    train["k"] = train.groupby("user_id").cumcount()
    a = apps[apps["UserID"].isin(set(train["user_id"]))].copy()
    a["k"] = a.groupby("UserID").cumcount()
    m = train.merge(a, left_on=["user_id", "k"], right_on=["UserID", "k"])
    verifica(len(m) == len(train) == len(a), "train.csv e apps.tsv non sono allineati")
    verifica(m.groupby("item_id")["JobID"].nunique().max() == 1
             and m.groupby("JobID")["item_id"].nunique().max() == 1, "la mappa non e' univoca")
    mappa = m.drop_duplicates("item_id").set_index("item_id")["JobID"]

    parti = []
    for file, parte in (("test_tr", "storico"), ("test_te", "nascosto")):
        d = pd.read_csv(f"{PROCESSATI}/{file}.csv")
        parti.append(pd.DataFrame({"UserID": d["user_id"], "JobID": d["item_id"].map(mappa), "parte": parte}))
    split = pd.concat(parti)
    verifica(split["JobID"].notna().all(), "alcuni lavori di test non sono nella mappa")
    split["JobID"] = split["JobID"].astype(int)
    vere = set(zip(apps["UserID"], apps["JobID"]))
    verifica(all(c in vere for c in zip(split["UserID"], split["JobID"])), "candidature inesistenti in apps.tsv")

    split.to_csv(OUTPUT, index=False)
    print(f"{OUTPUT}: {len(split)} righe, {split['UserID'].nunique()} utenti di test, "
          f"{split.loc[split['parte'] == 'nascosto', 'UserID'].nunique()} con un lavoro nascosto")


if __name__ == "__main__":
    main()
