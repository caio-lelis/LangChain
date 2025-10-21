from openai import OpenAI
from groq import Groq

from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")



atividade = "musica"
numero_criancas = 2
numero_dias = 7

prompt = f"Crie um roteiro de viagem de {numero_dias} dias, para uma família com {numero_criancas}, que gosta de {atividade}" 

cliente = Groq(api_key=api_key)

resposta = cliente.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "system", "content": "Você é um assistente útil que ajuda a criar roteiros de viagem personalizados."},
        {"role": "user", "content": prompt}
    ]
)

response = resposta.choices[0].message.content
print(response)