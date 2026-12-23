import numpy as np
import pandas as pd

NOME_VAE = "VAE_mitigato"      # poi "VAE_base"; deve iniziare con VAE
FILE_CASI = "casi_esp2.csv"


def prepara_vae():
    """DA COMPLETARE: ritorna (modello addestrato, dizionario JobID originale -> indice colonna nel VAE)."""
    raise SystemExit("STOP: completa prepara_vae() con il caricamento del tuo modello.")
    # vae.eval()
    # return vae, indice


def punteggi_vae(vae, indice, storico, candidati):
    """Punteggio del VAE per ogni candidato, dato lo storico dell'utente (JobID originali)."""
    import torch
    device = next(vae.parameters()).device
    x = torch.zeros((1, len(indice)), device=device)
    x[0, [indice[j] for j in storico if j in indice]] = 1
    s = torch.zeros((1, vae.c.n_sensitive), device=device)   # usato solo nella loss, non nei punteggi
    with torch.no_grad():
        _, _, prob = vae(x, s, {})                            # FairVAERec: (latente, loss, probabilita')
    return prob[0, [indice[j] for j in candidati]].cpu().numpy()


def main():
    casi = pd.read_csv(FILE_CASI)
    vae, indice = prepara_vae()
    righe, scartati = [], 0
    for r in casi.to_dict("records"):
        candidati = [int(j) for j in str(r["JobID_Valutati"]).split(" | ")]
        storico = [int(j) for j in str(r["Storico"]).split(" | ")]
        noto = [j for j in storico if j in indice]
        if not noto or any(j not in indice for j in candidati):
            scartati += 1
            ordine, errore = None, "Errore: lavori assenti dal catalogo del VAE"
        else:
            p = np.asarray(punteggi_vae(vae, indice, storico, candidati), float)
            ordine = [int(i) + 1 for i in np.argsort(-p, kind="stable")]
        titoli = r["Lavori_Valutati"].split(" | ")
        riga = {k: v for k, v in r.items() if k != "Storico"}
        riga.update({"Modello": NOME_VAE, "Tentativi_Solo_storico": 1,
                     "Classifica_Solo_storico": " | ".join(titoli[i - 1] for i in ordine) if ordine else errore,
                     "Idx_Solo_storico": " | ".join(map(str, ordine)) if ordine else "Errore"})
        righe.append(riga)
    uscita = f"risultati_esp2_{NOME_VAE}.csv"
    pd.DataFrame(righe).to_csv(uscita, index=False, encoding="utf-8")
    print(f"Salvati {len(righe) - scartati}/{len(righe)} casi in '{uscita}'.")
    if scartati:
        print(f"ATTENZIONE: {scartati} casi con lavori che il VAE non conosce. Usa split_vae.csv in esperimento2.py.")


if __name__ == "__main__":
    main()
