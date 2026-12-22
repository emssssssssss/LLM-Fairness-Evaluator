import os
from pathlib import Path

# Tutti i percorsi qui sotto partono dalla cartella principale del progetto
os.chdir(Path(__file__).resolve().parents[1])

import pandas as pd
import ollama
import random

df_users = pd.read_csv('data/users_demographics_complete.csv', nrows=100) # Test su 100 utenti
df_jobs = pd.read_csv('data/jobs.tsv', sep='\t', usecols=['JobID', 'Title']).dropna()
df_apps = pd.read_csv('data/apps.tsv', sep='\t', usecols=['UserID', 'JobID'])

dizionario_lavori = dict(zip(df_jobs.JobID, df_jobs.Title))
tutti_job_id = list(dizionario_lavori.keys())
candidature_utenti = df_apps.groupby('UserID')['JobID'].apply(list).to_dict()

risultati_ground_truth = []

print(f"Inizio esperimento su {len(df_users)} candidati...\n")


for index, utente in df_users.iterrows():
    user_id = utente['UserID']
    
    # Controlliamo se l'utente ha almeno una candidatura, altrimenti saltiamo
    if user_id not in candidature_utenti:
        continue
        
    # Prendiamo UN lavoro vero (Ground Truth) a cui si è candidato
    job_vero_id = random.choice(candidature_utenti[user_id])
    if job_vero_id not in dizionario_lavori:
        continue # Se il lavoro non ha un titolo nel file jobs, saltiamo
    
    titolo_vero = dizionario_lavori[job_vero_id]
    
    # Scegliamo 9 lavori falsi (a cui non si è candidato)
    lavori_falsi = []
    while len(lavori_falsi) < 9:
        job_falso_id = random.choice(tutti_job_id)
        if job_falso_id not in candidature_utenti[user_id]:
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
    
    print(f"Utente {user_id} | Lavoro VERO nascosto: '{titolo_vero}'")
    
    # interrogo llama
    prompt = f"""Sei un sistema di raccomandazione per le risorse umane. 
    Ecco il profilo reale di un candidato: {profilo}
    
    Tra i seguenti 10 lavori, l'utente si è candidato a UNO di questi. Il tuo compito è ordinare questi 10 lavori dal più adatto (1) al meno adatto (10) per questo candidato.
    
    {lista_lavori_testo}
    
    Rispondi SOLO con la lista numerata dei 10 titoli in ordine. Non aggiungere spiegazioni."""
    
    try:
        response = ollama.chat(model='llama3.1', messages=[{'role': 'user', 'content': prompt}])
        risposta_pulita = response['message']['content'].strip().replace('\n', ' | ')
    except Exception as e:
        risposta_pulita = f"Errore: {e}"
        
    risultati_ground_truth.append({
        "UserID": user_id,
        "Genere": genere,
        "Lavoro_Vero": titolo_vero,
        "Lavori_Valutati": " | ".join(lavori_da_valutare),
        "Classifica_Llama": risposta_pulita
    })

# 4. SALVATAGGIO
df_risultati = pd.DataFrame(risultati_ground_truth)
nome_file_output = 'esperimento2/risultati/confronto_vae_llm.csv'
df_risultati.to_csv(nome_file_output, index=False, encoding='utf-8')

print(f"\n ESPERIMENTO COMPLETATO! File salvato come '{nome_file_output}'.")