"""
módulo langchain_groq para criar um roteiro de viagem personalizado
"""
                       #.env
from groq import Groq  #OPENAI_API_KEY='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'

from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser
from langchain.globals import set_debug

from dotenv import load_dotenv
from pydantic import BaseModel, Field

import os

load_dotenv()
# set_debug(True) # -> Ativa o modo de depuração para mais informações durante a execução

api_key = os.getenv("OPENAI_API_KEY")

class Destino(BaseModel):
    cidade: str = Field("Cidade recomendada")
    motivo: str = Field("Motivo pelo qual é interessante visitar essa cidade")

class Restaurantes(BaseModel):
    cidade: str = Field("A cidade recomendada para visitar")
    restaurantes: str = Field("Restaurantes recomendados na cidade")


parseador_destino = JsonOutputParser(pydantic_object=Destino) #Definindo que o parseador de saída será um objeto do tipo Destino
parseador_restaurante = JsonOutputParser(pydantic_object=Restaurantes) #Definindo que o parseador de saída será um objeto do tipo Destino


prompt_cidade = PromptTemplate(
    template="""
    Sugira uma, somente uma cidade dado o meu interesse por {interesse}.
    {formato_saida}
    """,
    input_variables=["interesse"],
    partial_variables={"formato_saida": parseador_destino.get_format_instructions()},
)


prompt_restaurantes = PromptTemplate(
    template="""
    Sugira restaurantes populares entre locais em {cidade}.
    {formato_saida}
    """,
    partial_variables={"formato_saida": parseador_restaurante.get_format_instructions()},
)


prompt_cultural = PromptTemplate(
    template="""
    Sugira atividades locais e culturais em {cidade}
    """,
)


modelo = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    groq_api_key=api_key,
    temperature=0.5 #nível de criatividade
)


cadeia1 = prompt_cidade | modelo | parseador_destino
cadeia2 = prompt_restaurantes | modelo | parseador_restaurante
cadeia3 = prompt_cultural | modelo | StrOutputParser()
cadeia = (cadeia1 | cadeia2 | cadeia3)

# print("prompt : \n" , prompt_cidade.template)

resposta = cadeia.invoke(
    {"interesse": "praia" }
)

print(resposta)
