import ollama

print("Inizio a pensare...")

response = ollama.chat(model='llama3.1', messages=[
  {
    'role': 'user',
    'content': 'Sei un selezionatore esperto. Rispondi in una sola frase: sei pronto a valutare i candidati?'
  },
])

print("\n Llama risponde:")
print(response['message']['content'])