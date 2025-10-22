"""
módulo langchain_groq para criar um roteiro de viagem personalizado
"""
                       #.env
from groq import Groq 
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal, TypedDict
import os

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

modelo = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    groq_api_key=api_key,
    temperature=0.5
)

class Rota (TypedDict):
    destino: Literal["praia", "montanha"]

prompt_consultor_praia = ChatPromptTemplate.from_messages(  
    [
        ("system", "Apresente-se como Sra praia. Você é uma especialista em viagens com destino a praia"),
        ("human", "{query}"),
    ])

prompt_consultor_montanha = ChatPromptTemplate.from_messages(  
    [
        ("system", "Apresente-se como Sr montanha. Você é uma especialista em viagens com destinos a montanhas e atividades radicais"),
        ("human", "{query}"),
    ])

cadeia_praia = prompt_consultor_praia | modelo | StrOutputParser()
cadeia_montanha = prompt_consultor_montanha | modelo | StrOutputParser()



prompt_roteador = ChatPromptTemplate.from_messages(  
    [
        ("system", "Responda apenas com praia ou montanha."),
        ("human", "{query}"),
    ])

roteador = prompt_roteador | modelo.with_structured_output(Rota)

def response(pergunta: str) -> str:
    rota = roteador.invoke({"query": pergunta})
    print(rota)
    if rota["destino"] == "praia":
        return cadeia_praia.invoke({"query": pergunta})
    else:
        return cadeia_montanha.invoke({"query": pergunta})

print(response("Quero fazer uma viagem a praias brasileiras quentes. O que você recomenda?"))