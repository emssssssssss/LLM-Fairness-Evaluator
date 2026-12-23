"""Crea data/processed_corretto: stessa divisione e stessi lavori di data/processed,
ma con genere ed eta' presi dal file demografico corretto (lo stesso usato dagli LLM).

La divisione resta identica, quindi esperimento2/split_vae.csv rimane valido.
Eta': 1 = almeno 40 anni (soglia della legge USA contro la discriminazione per eta'), 0 = meno di 40.
"""
import os
import shutil
from pathlib import Path

import pandas as pd

os.chdir(Path(__file__).resolve().parents[1])
VECCHIA, NUOVA = Path("data/processed"), Path("data/processed_corretto")
UTENTI = "data/utenti/users_demographics_complete_complete.csv"
SOGLIA_ETA = 40


def main():
    vecchi = pd.read_csv(VECCHIA / "user_info.csv")
    u = pd.read_csv(UTENTI, usecols=["UserID", "BLS_Occupation", "Inferred_Gender", "Estimated_Age"])
    u = u.drop_duplicates("UserID").set_index("UserID").reindex(vecchi["user_id"])
    if u["Inferred_Gender"].isna().any() or u["Estimated_Age"].isna().any():
        raise SystemExit("STOP: alcuni utenti del VAE non hanno genere o eta' nel file corretto")

    NUOVA.mkdir(exist_ok=True)
    for f in ("train.csv", "val_tr.csv", "val_te.csv", "test_tr.csv", "test_te.csv", "unique_items.txt"):
        shutil.copy2(VECCHIA / f, NUOVA / f)
    nuovi = pd.DataFrame({
        "user_id": vecchi["user_id"].values,
        "gender": (u["Inferred_Gender"] == "F").astype(int).values,
        "age": (u["Estimated_Age"] >= SOGLIA_ETA).astype(int).values,
    })
    nuovi.to_csv(NUOVA / "user_info.csv", index=False)

    print(f"{NUOVA}: {len(nuovi)} utenti")
    print(f"genere uguale al vecchio: {(nuovi['gender'] == vecchi['gender']).mean():.1%}")
    for nome, file in (("train", "train"), ("validazione", "val_tr"), ("test", "test_tr")):
        s = nuovi[nuovi["user_id"].isin(pd.read_csv(NUOVA / f"{file}.csv")["user_id"])]
        print(f"{nome}: {len(s)} utenti | donne {s['gender'].mean():.1%} | 40+ {s['age'].mean():.1%}")


if __name__ == "__main__":
    main()
