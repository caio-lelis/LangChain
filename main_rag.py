import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_openai import OpenAIEmbeddings
# from langchain_groq.embeddings import GroqEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

modelo = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    groq_api_key=api_key,
    temperature=0.5
)

embeddings = OpenAIEmbeddings()

documento = TextLoader("documentos/GTB_gold_Nov23.txt", 
                       encoding="utf-8"
                       ).load()

pedacos = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
).split_documents(documento)

dados_recuperaveis = FAISS.from_documents(
    pedacos,
    embeddings
).as_retriever(search_kwargs={"k":2})

prompt_consulta_seguro = ChatPromptTemplate.from_messages([
    ("system", "Responda exclusivamente usando o conteudo fornecido."),
    ("human", "{query} \n \n \n Conteudo: {context} \n \n \n Resposta:"),
])

cadeia = prompt_consulta_seguro | modelo | StrOutputParser()

def responder(pergunta: str) -> str:
    trechos = dados_recuperaveis.invoke(pergunta)
    contexto = "\n \n ".join([um_trecho.page_content for um_trecho in trechos])
    return cadeia.invoke({
        "query": pergunta,
        "context": contexto
    })
    
print(responder("Como devo proceder caso tenha um item roubado durante minha viagem?"))
