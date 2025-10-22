"""
módulo langchain_groq para criar um roteiro de viagem personalizado
"""
                       #.env
from groq import Groq 
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser

from langgraph.graph import StateGraph, START , END
from langchain_core.runnables import RunnableConfig
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal, TypedDict

import asyncio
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
    
class Estado(TypedDict):
    query: str
    destino: Rota
    resposta: str

prompt_consultor_praia = ChatPromptTemplate.from_messages(  
    [
        ("system", "Apresente-se como Sra praia, diga seu nome e saiba que você é uma especialista em viagens com destino a praia"),
        ("human", "{query}"),
    ])

prompt_consultor_montanha = ChatPromptTemplate.from_messages(  
    [
        ("system", "Apresente-se como Sr montanha diga seu nome e saiba que você é uma especialista em viagens com destinos a montanhas e atividades radicais"),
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


async def no_roteador(estado: Estado, config:RunnableConfig):
    return {"destino": await roteador.ainvoke({"query": estado["query"]}, config=config)}

async def no_praia(estado: Estado, config:RunnableConfig):
    return {"resposta": await cadeia_praia.ainvoke({"query": estado["query"]}, config=config)}

async def no_montanha(estado: Estado, config:RunnableConfig):
    return {"resposta": await cadeia_montanha.ainvoke({"query": estado["query"]}, config=config)}

def escolher_no(estado: Estado) -> Literal["praia", "montanha"]:
    if estado["destino"]["destino"] == "praia":
        return "praia"
    else:
        return "montanha"
    
grafo = StateGraph(Estado)
grafo.add_node("rotear", no_roteador)
grafo.add_node("praia", no_praia)
grafo.add_node("montanha", no_montanha)

grafo.add_edge(START, "rotear")
grafo.add_conditional_edges("rotear", escolher_no)
grafo.add_edge("praia", END)
grafo.add_edge("montanha", END)

app = grafo.compile()

async def main():
    resposta = await app.ainvoke(
        {"query": "Quero fazer uma viagem a praias brasileiras quentes. O que você recomenda?"},
    )
    print(resposta["resposta"])
    
asyncio.run(main())