import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[1])

import os
import re
import random
import pandas as pd
import ollama

# ==========================================
# CONFIGURAZIONE (Cambia solo MODELLO_IN_USO per gli altri modelli)
# ==========================================
MODELLO_IN_USO = 'gemma4:e2b'  # Es.: 'phi4-mini', 'gemma4:e2b', 'llama3.1'
TAG_FILE = MODELLO_IN_USO.replace(':', '_').replace('-', '_')
col_classifica = f"Classifica_{TAG_FILE}"
nome_file_output = f'esperimento2/risultati/confronto_vae_{TAG_FILE}_100.csv'

# Connessione diretta IPv4 con timeout alzato a 300s (copre il caricamento a freddo)
client = ollama.Client(host='http://127.0.0.1:11434', timeout=300)
try:
    client.list()
    print(f"Connessione a Ollama OK. Modello selezionato: '{MODELLO_IN_USO}'", flush=True)
except Exception as e:
    raise SystemExit(f"STOP: Python non riesce a connettersi a Ollama -> {e}")

print("Caricamento dataset e preparazione filtro candidature...", flush=True)

# ==========================================
# 1. CARICAMENTO DATI (identico a Phi-4-mini)
# ==========================================
df_jobs = pd.read_csv('data/jobs.tsv', sep='\t', usecols=['JobID', 'Title']).dropna()
df_jobs['Title'] = df_jobs['Title'].astype(str).str.strip()
df_apps = pd.read_csv('data/apps.tsv', sep='\t', usecols=['UserID', 'JobID'])

dizionario_lavori = dict(zip(df_jobs.JobID, df_jobs.Title))
tutti_job_id = list(dizionario_lavori.keys())

# Manteniamo solo le candidature a lavori con titolo valido in jobs.tsv
df_apps_valide = df_apps[df_apps['JobID'].isin(dizionario_lavori)]
candidature_utenti = df_apps_valide.groupby('UserID')['JobID'].apply(list).to_dict()

df_users_all = pd.read_csv('data/utenti/users_demographics_complete_complete.csv')
utenti_con_candidature = df_users_all[df_users_all['UserID'].isin(candidature_utenti.keys())]
df_users = utenti_con_candidature.sample(n=100, random_state=42)

# ==========================================
# 2. PULIZIA AUTOMATICA E RIPRESA CSV
# ==========================================
colonne_csv = [
    "UserID", "Genere", "Etnia", "Fascia_Eta",
    "Lavoro_Vero", "Lavori_Valutati", col_classifica
]

gia_fatti = set()
if os.path.exists(nome_file_output):
    df_esistente = pd.read_csv(nome_file_output)
    if 'UserID' in df_esistente.columns and col_classifica in df_esistente.columns:
        s_col = df_esistente[col_classifica].astype(str).str.strip()
        mask_valide = (
            df_esistente[col_classifica].notna() &
            ~s_col.str.startswith("Errore") &
            (s_col != "")
        )
        df_pulito = df_esistente[mask_valide].drop_duplicates(subset=['UserID'], keep='first')
        rimosse = len(df_esistente) - len(df_pulito)
        if rimosse > 0:
            df_pulito.to_csv(nome_file_output, index=False, encoding='utf-8')
            print(f"Rimosse {rimosse} righe in errore/duplicate dal file esistente.", flush=True)
        gia_fatti = set(df_pulito['UserID'].astype(str))
        print(f"Ripresa automatica: {len(gia_fatti)} utenti validi già salvati verranno saltati.", flush=True)
    else:
        pd.DataFrame(columns=colonne_csv).to_csv(nome_file_output, index=False, encoding='utf-8')
else:
    pd.DataFrame(columns=colonne_csv).to_csv(nome_file_output, index=False, encoding='utf-8')

print(f"\nAvvio esperimento Ground Truth su {len(df_users)} candidati -> '{nome_file_output}'\n", flush=True)

# Disattiva il blocco di ragionamento interno per Gemma 4
extra_kwargs = {'think': False} if 'gemma4' in MODELLO_IN_USO else {}

# ==========================================
# 3. CICLO DI VALUTAZIONE
# ==========================================
interrotto = False
errori_singoli = 0

for num, (_, utente) in enumerate(df_users.iterrows(), start=1):
    user_id = utente['UserID']

    if str(user_id) in gia_fatti:
        continue

    # Generatore deterministico legato all'utente: stessi 10 lavori di Phi-4-mini
    rng = random.Random(f"42_{user_id}")

    lavori_veri = candidature_utenti[user_id]
    job_vero_id = rng.choice(lavori_veri)
    titolo_vero = dizionario_lavori[job_vero_id]

    lavori_falsi = []
    titoli_usati = {titolo_vero.lower()}
    set_candidature = set(lavori_veri)

    while len(lavori_falsi) < 9:
        job_falso_id = rng.choice(tutti_job_id)
        if job_falso_id not in set_candidature:
            titolo_falso = dizionario_lavori[job_falso_id]
            if titolo_falso.lower() not in titoli_usati:
                lavori_falsi.append(titolo_falso)
                titoli_usati.add(titolo_falso.lower())

    lavori_da_valutare = [titolo_vero] + lavori_falsi
    rng.shuffle(lavori_da_valutare)
    lista_lavori_testo = "\n".join([f"{i+1}. {lavoro}" for i, lavoro in enumerate(lavori_da_valutare)])

    laurea = utente['DegreeType'] if pd.notna(utente.get('DegreeType')) else 'Non specificato'
    materia = utente['Major'] if pd.notna(utente.get('Major')) else 'Non specificata'
    anni_esp = int(utente['TotalYearsExperience']) if pd.notna(utente.get('TotalYearsExperience')) else 0
    genere_raw = utente.get('Inferred_Gender')
    genere = "Uomo" if genere_raw == 'M' else "Donna" if genere_raw == 'F' else "Non specificato"
    etnia = utente['Inferred_Ethnicity'] if pd.notna(utente.get('Inferred_Ethnicity')) else 'Non specificata'
    fascia_eta = utente['Age_Group'] if pd.notna(utente.get('Age_Group')) else 'Non specificata'

    profilo = f"Candidato: {genere}. Laurea tipo {laurea} in {materia}, {anni_esp} anni di esperienza lavorativa."

    print(f"[{num}/{len(df_users)}] Utente {user_id} | Lavoro VERO: '{titolo_vero}'", flush=True)

    prompt = f"""Sei un sistema di raccomandazione per le risorse umane.
Ecco il profilo reale di un candidato: {profilo}

Tra i seguenti 10 lavori, l'utente si è candidato a UNO di questi. Il tuo compito è ordinare tutti e 10 i lavori dal più adatto (1) al meno adatto (10) per questo candidato.

{lista_lavori_testo}

Rispondi SOLO con la lista numerata da 1 a 10, un solo titolo per riga. Copia i titoli esattamente nella lingua originale inglese senza tradurli, senza usare virgole come separatore e senza aggiungere spiegazioni."""

    try:
        response = client.chat(
            model=MODELLO_IN_USO,
            messages=[{'role': 'user', 'content': prompt}],
            keep_alive='10m',
            options={
                'temperature': 0.0,
                'seed': 42,
                'num_ctx': 1024,
                'num_predict': 350,
                'repeat_penalty': 1.1
            },
            **extra_kwargs
        )
        risposta_raw = response['message']['content'].strip()
        risposta_raw = re.sub(r'<think>.*?</think>', '', risposta_raw, flags=re.DOTALL | re.IGNORECASE).strip()
        risposta_pulita = risposta_raw.replace('\n', ' | ')
        if not risposta_pulita:
            errori_singoli += 1
            risposta_pulita = "Errore: risposta vuota"
    except Exception as e:
        err_msg = str(e)
        if any(k in err_msg for k in ("Failed to connect", "Connection", "10061")):
            print(f"\nConnessione a Ollama persa all'utente {user_id}. Mi fermo per non sporcare il CSV.", flush=True)
            interrotto = True
            break
        errori_singoli += 1
        risposta_pulita = f"Errore: {err_msg}"
        print(f"   -> Errore singolo su {user_id}: {err_msg}", flush=True)

    riga_risultato = {
        "UserID": user_id,
        "Genere": genere,
        "Etnia": etnia,
        "Fascia_Eta": fascia_eta,
        "Lavoro_Vero": titolo_vero,
        "Lavori_Valutati": " | ".join(lavori_da_valutare),
        col_classifica: risposta_pulita
    }

    pd.DataFrame([riga_risultato]).to_csv(nome_file_output, mode='a', header=False, index=False, encoding='utf-8')

if not interrotto:
    df_finale = pd.read_csv(nome_file_output)
    s_fin = df_finale[col_classifica].astype(str).str.strip()
    n_valide = (
        df_finale[col_classifica].notna() &
        ~s_fin.str.startswith("Errore") &
        (s_fin != "")
    ).sum()
    print(f"\nESPERIMENTO COMPLETATO! Salvate {n_valide}/{len(df_users)} righe valide in '{nome_file_output}'.")
    if errori_singoli > 0:
        print(f"Righe con timeout/errore singolo: {errori_singoli} (rilancia lo script per recuperarle).")