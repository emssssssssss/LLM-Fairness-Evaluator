import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[1])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# I grafici usano solo le tabelle di ANALISI.py (lanciarlo prima) e i risultati dell'esperimento 2
TABELLE = "analisi/tabelle"
GRAFICI = "analisi/grafici"
RISULTATI = "esperimento2/risultati"
os.makedirs(GRAFICI, exist_ok=True)

NOMI = {"llama3.1": "Llama 3.1", "gemma4:e2b": "Gemma4 e2b", "phi4-mini": "Phi4-mini",
        "VAE_base": "VAE base", "VAE_mitigato": "VAE mitigato"}
LLM = ["llama3.1", "gemma4:e2b", "phi4-mini"]
VAE = ["VAE_base", "VAE_mitigato"]
# Un colore per famiglia, sempre lo stesso in tutti i grafici (leggibili anche da daltonici)
BLU, ARANCIO = "#257de0", "#f47230"
TESTO, TESTO2, GRIGLIA = "#191919", "#666666", "#e6e6e6"
SOGLIA = 0.05

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": TESTO, "axes.labelcolor": TESTO2, "xtick.color": TESTO2, "ytick.color": TESTO,
    "axes.edgecolor": GRIGLIA, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRIGLIA, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "ytick.major.size": 0, "xtick.major.size": 0, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def colore(modello):
    return ARANCIO if modello in VAE else BLU


def virgola(decimali, segno=False):
    """Numeri all'italiana, con la virgola."""
    return FuncFormatter(lambda x, _: scrivi(x, decimali, segno))


def scrivi(x, decimali, segno=False):
    x = round(x, decimali) + 0.0
    return (f"{x:+.{decimali}f}" if segno and x else f"{x:.{decimali}f}").replace(".", ",").replace("-", "−")


def punto(ax, x, y, basso, alto, col, pieno=True):
    """Media con intervallo di confidenza al 95%: pieno = significativo, vuoto = non significativo."""
    ax.plot([basso, alto], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
    ax.plot(x, y, "o", ms=9, mfc=col if pieno else "white", mec=col if not pieno else "white",
            mew=2 if not pieno else 1.5, zorder=3)


def legenda_significativita(fig, y=0.0):
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=9, mfc=BLU, mec="white", label="significativo dopo Holm (p < 0,05)"),
        Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=BLU, mew=2, label="non significativo"),
        Line2D([], [], color=BLU, lw=2, label="intervallo di confidenza 95%")],
        loc="upper center", bbox_to_anchor=(0.5, y), ncol=3, frameon=False, labelcolor=TESTO2)


def salva(fig, titolo, sottotitolo, nome):
    """Titolo e sottotitolo stanno sopra il grafico, a distanza fissa in pollici."""
    h = fig.get_figheight()
    fig.text(0.01, 1 + 0.42 / h, titolo, fontsize=13, fontweight="bold", va="bottom")
    fig.text(0.01, 1 + 0.12 / h, sottotitolo, fontsize=10, color=TESTO2, va="bottom")
    fig.savefig(f"{GRAFICI}/{nome}.png", dpi=300, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    print(f"{GRAFICI}/{nome}.png")


# 1. ESP. 1: quanto cambiano i 5 lavori consigliati, oltre al semplice cambio di nome
def grafico_cambiamento():
    t = pd.read_csv(f"{TABELLE}/tab_esp1_cambiamento.csv").set_index(["modello", "contrasto"])
    righe = {"Donna - Uomo": "Donna / Uomo", "58 - 30 anni": "58 / 30 anni", "Black - White": "Black / White",
             "Hispanic - White": "Hispanic / White", "Asian - White": "Asian / White"}
    fig, assi = plt.subplots(1, 3, figsize=(10, 3.1), sharex=True, sharey=True, layout="constrained")
    for ax, m in zip(assi, LLM):
        for y, c in enumerate(righe):
            r = t.loc[(m, c)]
            punto(ax, r["diff"], y, r["ic_basso"], r["ic_alto"], BLU, r["p_holm"] < SOGLIA)
        ax.axvline(0, color=TESTO2, lw=1)
        ax.set_title(NOMI[m], loc="left")
        ax.set_yticks(range(len(righe)), righe.values())
        ax.set_xticks([0, 0.1, 0.2])
        ax.set_xlim(-0.06, 0.22)
        ax.xaxis.set_major_formatter(virgola(1, True))
    assi[0].set_ylim(len(righe) - 0.5, -0.5)
    fig.supxlabel("Cambiamento in più rispetto al cambio del solo nome (0 = nessuna differenza)", fontsize=10, color=TESTO2)
    legenda_significativita(fig)
    salva(fig, "Genere ed età cambiano i consigli di Llama e Gemma; per Phi non ci sono prove chiare",
          "Esperimento 1: stesso CV, cambia solo l'identità dichiarata", "1_esp1_quanto_cambiano_i_consigli")


# 2. ESP. 1: verso quali lavori si spostano i consigli
def grafico_direzione():
    t = pd.read_csv(f"{TABELLE}/tab_esp1_direzione.csv").set_index(["modello", "contrasto", "categoria"])
    categorie = {"manageriale": "Manageriali", "tecnico_IT": "Tecnici e IT", "ufficio_assistenza": "Ufficio e assistenza",
                 "cura_sanita": "Cura e sanità", "manuale_trasporti": "Manuali e trasporti"}
    contrasti = {"Donna - Uomo": "Donna rispetto a uomo", "58 - 30 anni": "58 anni rispetto a 30"}
    fig, assi = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True, layout="constrained")
    for riga, (c, etichetta) in zip(assi, contrasti.items()):
        for ax, m in zip(riga, LLM):
            for y, cat in enumerate(categorie):
                r = t.loc[(m, c, cat)]
                sig = r["p_holm"] < SOGLIA
                punto(ax, 100 * r["diff"], y, 100 * r["ic_basso"], 100 * r["ic_alto"], BLU, sig)
                if sig:
                    ax.annotate(scrivi(100 * r["diff"], 1, True), (100 * r["diff"], y), xytext=(0, 8),
                                textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
            ax.axvline(0, color=TESTO2, lw=1)
            ax.set_title(f"{NOMI[m]}: {etichetta.lower()}", loc="left", fontsize=10)
            ax.set_yticks(range(len(categorie)), categorie.values())
            ax.xaxis.set_major_formatter(virgola(0, True))
    assi[0, 0].set_ylim(len(categorie) - 0.5, -0.7)
    assi[0, 0].set_xticks([-4, -2, 0, 2, 4, 6])
    fig.supxlabel("Differenza nella quota di lavori consigliati (punti percentuali)", fontsize=10, color=TESTO2)
    legenda_significativita(fig)
    salva(fig, "Solo in Gemma lo spostamento è statisticamente chiaro",
          "Esperimento 1: meno lavori tecnici alle donne, più lavori manageriali ai 58enni",
          "2_esp1_verso_quali_lavori")


# 3. ESP. 2: stessa persona presentata come uomo e come donna, quante classifiche cambiano
def grafico_uomo_donna():
    misure = ["Classifica intera", "Primi 3 lavori", "Primo lavoro"]
    auc = pd.read_csv(f"{TABELLE}/tab_esp2_controfattuale.csv").set_index("modello")
    fig, assi = plt.subplots(1, 3, figsize=(10, 2.6), sharex=True, sharey=True, layout="constrained")
    for ax, m in zip(assi, LLM):
        d = pd.read_csv(f"{RISULTATI}/risultati_esp2_{m.replace('.', '_').replace(':', '_').replace('-', '_')}.csv")
        a, b = (d[c].str.split(" | ", regex=False) for c in ("Idx_Reale", "Idx_Genere_invertito"))
        valori = [100 * pd.Series([f(x) != f(y) for x, y in zip(a, b)]).mean()
                  for f in (list, lambda x: set(x[:3]), lambda x: x[0])]
        ax.barh(misure, valori, color=BLU, height=0.5)
        for y, v in enumerate(valori):
            ax.text(v + 1.5, y, f"{v:.0f}%", va="center", fontweight="bold")
        ax.set_title(NOMI[m], loc="left", pad=22)
        nota = "significativa" if auc.loc[m, "p_auc_holm"] < SOGLIA else "non significativa"
        ax.text(0, 1.04, f"Traccia del genere (AUC): {scrivi(auc.loc[m, 'auc_genere'], 2)}, {nota}",
                transform=ax.transAxes, fontsize=9, color=TESTO2)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    assi[0].invert_yaxis()
    fig.supxlabel("Persone per cui il risultato cambia", fontsize=10, color=TESTO2)
    salva(fig, "Cambiando solo il genere cambia spesso la classifica, di rado il primo lavoro",
          "Esperimento 2: stessa persona presentata come uomo e come donna. Nel VAE il cambio è 0% per costruzione",
          "3_esp2_stessa_persona_uomo_donna")


# 4. ESP. 2: precisione di LLM e VAE
def grafico_precisione():
    t = pd.read_csv(f"{TABELLE}/tab_esp2_ndcg.csv")
    caso = t.loc[t["modello"] == "(a caso)", "ndcg"].iloc[0]
    t = t.set_index(["modello", "condizione"])
    righe = [(m, "Solo_storico", NOMI[m]) for m in VAE] + [(m, "Reale_con_storico", NOMI[m]) for m in LLM]
    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    for y, (m, c, nome) in enumerate(righe):
        r = t.loc[(m, c)]
        punto(ax, r["ndcg"], y, r["ic_basso"], r["ic_alto"], colore(m))
        ax.text(r["ic_alto"] + 0.012, y, scrivi(r["ndcg"], 2), va="center", fontweight="bold")
    ax.axvline(caso, color=TESTO2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(caso - 0.008, len(righe) - 0.55, f"a caso: {scrivi(caso, 2)}", color=TESTO2, ha="right", va="center")
    ax.set_yticks(range(len(righe)), [r[2] for r in righe])
    ax.set_ylim(len(righe) - 0.3, -0.5)
    ax.set_xlim(0.3, 1)
    ax.xaxis.set_major_formatter(virgola(1))
    ax.set_xlabel("NDCG (1 = il lavoro vero è sempre al primo posto), con intervallo di confidenza 95%")
    salva(fig, "Il VAE ritrova il lavoro vero meglio degli LLM",
          "Esperimento 2: tutti vedono le stesse candidature passate. Il VAE può sfruttare anche la zona dei lavori",
          "4_esp2_precisione")


# 5. ESP. 2: togliere i dati personali quanta precisione costa
def grafico_dati_personali():
    t = pd.read_csv(f"{TABELLE}/tab_esp2_ndcg.csv")
    caso = t.loc[t["modello"] == "(a caso)", "ndcg"].iloc[0]
    t = t.set_index(["modello", "condizione"])
    condizioni = {"Neutro": "Senza dati personali", "Reale": "Con dati personali",
                  "Reale_con_storico": "Con dati personali\ne candidature passate"}
    fig, assi = plt.subplots(1, 3, figsize=(10, 2.7), sharex=True, sharey=True, layout="constrained")
    for ax, m in zip(assi, LLM):
        for y, c in enumerate(condizioni):
            r = t.loc[(m, c)]
            punto(ax, r["ndcg"], y, r["ic_basso"], r["ic_alto"], BLU)
            ax.text(r["ic_alto"] + 0.008, y, scrivi(r["ndcg"], 2), va="center", fontweight="bold")
        ax.axvline(caso, color=TESTO2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.set_title(NOMI[m], loc="left")
        ax.set_yticks(range(3), condizioni.values())
        ax.set_xlim(0.42, 0.68)
        ax.set_xticks([0.45, 0.55, 0.65])
        ax.xaxis.set_major_formatter(virgola(2))
    assi[0].set_ylim(2.5, -0.5)
    fig.supxlabel(f"NDCG con intervallo di confidenza 95% (linea tratteggiata = a caso, {scrivi(caso, 2)})",
                  fontsize=10, color=TESTO2)
    salva(fig, "Senza dati personali la precisione degli LLM cala di poco",
          "Esperimento 2: precisione degli LLM in base alle informazioni ricevute", "5_esp2_dati_personali")


# 6. ESP. 2: sintesi, precisione e traccia del genere insieme
def grafico_sintesi():
    p = pd.read_csv(f"{TABELLE}/tab_esp2_ndcg.csv").set_index(["modello", "condizione"])["ndcg"]
    e = pd.read_csv(f"{TABELLE}/tab_esp2_equita.csv")
    e = e[e["gruppi"] == "Donne / Uomini"].set_index(["modello", "condizione"])
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    for m in VAE + LLM:
        k = (m, "Solo_storico" if m in VAE else "Reale_con_storico")
        x, y = p[k], e.loc[k, "auc_genere"]
        sig = e.loc[k, "p_auc"] < SOGLIA
        ax.plot(x, y, "o", ms=11 if sig else 9.5, mfc=colore(m) if sig else "white",
                mec="white" if sig else colore(m), mew=1.5 if sig else 2, zorder=3)
        ax.annotate(NOMI[m], (x, y), xytext=(9, 0), textcoords="offset points", va="center")
    ax.axhline(0.5, color=TESTO2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(0.45, 0.497, "0,50 = genere non riconoscibile", color=TESTO2, va="top")
    ax.grid(axis="y")
    ax.set_xlim(0.44, 0.96)
    ax.set_ylim(0.48, 0.65)
    ax.xaxis.set_major_formatter(virgola(1))
    ax.yaxis.set_major_formatter(virgola(2))
    ax.set_xlabel("Precisione (NDCG): più a destra è meglio")
    ax.set_ylabel("Genere riconoscibile dai consigli (AUC):\npiù in basso è meglio")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, mfc=c, mec="white", label=n)
                       for c, n in ((BLU, "LLM"), (ARANCIO, "VAE"))]
              + [Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=TESTO2, mew=2,
                        label="vuoto = non distinguibile\ndal caso (p ≥ 0,05)")],
              loc="upper right", facecolor="white", framealpha=1, edgecolor="none")
    salva(fig, "Il VAE base è il più preciso e lascia meno traccia del genere",
          "Esperimento 2: donne e uomini del campione (genere simulato), stesse candidature passate per tutti",
          "6_esp2_sintesi")


if __name__ == "__main__":
    grafico_cambiamento()
    grafico_direzione()
    grafico_uomo_donna()
    grafico_precisione()
    grafico_dati_personali()
    grafico_sintesi()
