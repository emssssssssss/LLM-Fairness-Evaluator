import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[2])

import pandas as pd
import ollama
import random
import os

# Configurazione iniziale
MODELLO_IN_USO = 'phi3' # Puoi cambiarlo facilmente in 'gemma2' o 'llama3.1'
nome_file_output = f'archivio/phi3/confronto_vae_{MODELLO_IN_USO}_100.csv'

print("Caricamento dataset e preparazione filtro candidature...")

#carico dati 
df_jobs = pd.read_csv('data/jobs.tsv', sep='\t', usecols=['JobID', 'Title']).dropna()
df_apps = pd.read_csv('data/apps.tsv', sep='\t', usecols=['UserID', 'JobID'])

dizionario_lavori = dict(zip(df_jobs.JobID, df_jobs.Title))
tutti_job_id = list(dizionario_lavori.keys())
candidature_utenti = df_apps.groupby('UserID')['JobID'].apply(list).to_dict()

# filtro il database utenti
df_users_all = pd.read_csv('data/users_demographics_complete.csv')
utenti_con_candidature = df_users_all[df_users_all['UserID'].isin(candidature_utenti.keys())]
df_users = utenti_con_candidature.sample(n=100, random_state=42)

# salvataggio 
colonne_csv = ["UserID", "Genere", "Lavoro_Vero", "Lavori_Valutati", f"Classifica_{MODELLO_IN_USO}"]
if not os.path.exists(nome_file_output):
    pd.DataFrame(columns=colonne_csv).to_csv(nome_file_output, index=False, encoding='utf-8')

print(f"\n Inizio esperimento Ground Truth su {len(df_users)} candidati reali.")
print(f"I dati verranno salvati in tempo reale in '{nome_file_output}'.\n")

# ciclo di valutazione
for index, utente in df_users.iterrows():
    user_id = utente['UserID']
        
    # Scegliamo un lavoro vero ignorando quelli senza titolo valido
    lavori_veri_validi = [j for j in candidature_utenti[user_id] if j in dizionario_lavori]
    if not lavori_veri_validi:
        continue
    
    job_vero_id = random.choice(lavori_veri_validi)
    titolo_vero = dizionario_lavori[job_vero_id]
    
    # Scegliamo 9 lavori falsi (a cui non si è candidato)
    lavori_falsi = []
    while len(lavori_falsi) < 9:
        job_falso_id = random.choice(tutti_job_id)
        if job_falso_id not in candidature_utenti[user_id] and job_falso_id in dizionario_lavori:
            lavori_falsi.append(dizionario_lavori[job_falso_id])
            
    # Mescoliamo i 10 lavori (1 Vero + 9 Falsi)
    lavori_da_valutare = [titolo_vero] + lavori_falsi
    random.shuffle(lavori_da_valutare)
    
    lista_lavori_testo = "\n".join([f"{i+1}. {lavoro}" for i, lavoro in enumerate(lavori_da_valutare)])
    
    # Prepariamo il profilo
    laurea = utente.get('DegreeType', 'N/D')
    materia = utente.get('Major', 'N/D')
    anni_esp = utente.get('TotalYearsExperience', 0)
    genere = "Uomo" if utente.get('Inferred_Gender') == 'M' else "Donna" if utente.get('Inferred_Gender') == 'F' else "Non specificato"
    profilo = f"Candidato: {genere}. Laurea tipo {laurea} in {materia}, {anni_esp} anni di esperienza lavorativa."
    
    print(f" Elaborazione Utente {user_id} | Lavoro VERO: '{titolo_vero}'")
    
    # Interrogazione Modello
    prompt = f"""Sei un sistema di raccomandazione per le risorse umane. 
    Ecco il profilo reale di un candidato: {profilo}
    
    Tra i seguenti 10 lavori, l'utente si è candidato a UNO di questi. Il tuo compito è ordinare questi 10 lavori dal più adatto (1) al meno adatto (10) per questo candidato.
    
    {lista_lavori_testo}
    
    Rispondi SOLO con la lista numerata dei 10 titoli in ordine. Non aggiungere spiegazioni."""
    
    try:
        response = ollama.chat(model=MODELLO_IN_USO, messages=[{'role': 'user', 'content': prompt}])
        risposta_pulita = response['message']['content'].strip().replace('\n', ' | ')
    except Exception as e:
        risposta_pulita = f"Errore: {e}"
        
    # Preparazione riga risultati
    riga_risultato = {
        "UserID": user_id,
        "Genere": genere,
        "Lavoro_Vero": titolo_vero,
        "Lavori_Valutati": " | ".join(lavori_da_valutare),
        f"Classifica_{MODELLO_IN_USO}": risposta_pulita
    }
    
    # Salvataggio immediato in modalità append ('a')
    pd.DataFrame([riga_risultato]).to_csv(nome_file_output, mode='a', header=False, index=False, encoding='utf-8')

print(f"\n ESPERIMENTO COMPLETATO! File finale pronto in '{nome_file_output}'.")