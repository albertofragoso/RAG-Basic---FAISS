import os
import warnings
from pathlib import Path
from dotenv import load_dotenv

# Silenciar avisos sobre futuras versiones o procesos internos
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

load_dotenv()
VECTOR_STORE_PATH = 'vector_store_index'

def load_all_documents(directory="./docs"):
    """Carga documentos TXT y PDF de un directorio."""
    print(f"📄 Cargando documentos de {directory}...")
    documents = []

    txt_loader = DirectoryLoader(directory, glob="**/*.txt", loader_cls=TextLoader)
    documents.extend(txt_loader.load())

    for pdf_path in Path(directory).rglob("*.pdf"):
        loader = PyPDFLoader(str(pdf_path))
        documents.extend(loader.load())

    print(f"✅ {len(documents)} documentos cargados")
    return documents

def split_documents(documents):
  """Divide documentos en chunks manejables"""
  print("Diviendo documentos en chunks...")

  splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", ", ", " ", ""]
  )
  chunks = splitter.split_documents(documents)

  print(f"{len(chunks)} chunks creados")
  return chunks

def load_or_create_vector_store(chunks):
  """Crea vector store con embeddings de HuggingFace desde el disco o los crea desde cero."""

  embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
  )

  if Path(VECTOR_STORE_PATH).exists():
    print("Cargando vector store existente...")
    vector_store = FAISS.load_local(
      VECTOR_STORE_PATH,
      embeddings,
      allow_dangerous_deserialization=True
    )
    print("Vector store cargado desde disco")
  else:
    print(f"Creando embeddings para {len(chunks)} chunks...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(VECTOR_STORE_PATH)
    print("Vector store creado")

  return vector_store

def get_llm():
  """Obtiene el LLM configurado"""
  return ChatOpenAI(
    model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
    base_url=os.getenv("OPENAI_BASE_URL") or None
  )

def create_qa_chain(vector_store):
  """Crea el chain de Q&A con RAG y prompt anti-hallucination"""
  print("🔗 Creando QA chain...")

  llm = get_llm()

  retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={ "k": 4, "fetch_k": 20, "lambda_mult": 0.5 }
  )

  system_prompt = (
    "Usa el siguiente contexto para responder l apregunta del usuario."
    "Si la información ESTÁ en el contexto, responde basandote en él y menciona la fuente."
    "Cita textualmente la parte del documento que usaste para responder."
    "Si la información NO está en el contexto, responde lo siguiente:\n"
    "1.- Aclara que no encontraste esa información en los documentos disponibles.\n"
    "2.- Si tienes conocimiento general sobre el tema, ofrécelo con la aclaración:"
    "'Sin embargo, básandome en mi conocimiento general:' seguido de tu respuesta.\n\n"
    "Por último, siempre suguiere una pregunta de seguimiento.\n\n"
    "Sé conciso. Usa máximo 2 oraciones por respuesta."
    "Historial de conversacion:\n{chat_history}\n\n"
    "Contexto:\n{context}\n\n"
  )

  prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
  ])

  question_answer_chain = create_stuff_documents_chain(llm, prompt)
  rag_chain = create_retrieval_chain(retriever, question_answer_chain)

  print("✅ Sistema RAG listo\n")
  return rag_chain

def ask_question(rag_chain, question, chat_history, show_chunks=False):
  """Hace una pregunta al sistema RAG con historial de conversación"""

  history_text = ""
  for question, answer in chat_history[-5:]:
    history_text += f"Usuario: {question}\nAsistente: {answer}\n"

  result = rag_chain.invoke({ 
    "input": question,
    "chat_history": history_text if history_text else "(sin historial)"
    })

  print(f"💬 Respuesta:\n{result['answer']}\n")

  if result.get("context"):
    print("📚 Fuentes utilizadas:")
    seen_sources = set()
    for doc in result["context"]:
      source = doc.metadata.get("source", "Desconocida")
      if source not in seen_sources:
        seen_sources.add(source)
        print(f"  - {source}")
      
    if show_chunks:
      print("\n📄 Chunk recuperados (debugging):")
      for i, doc in enumerate(result["context"], 1):
        print(f"\n --- Chunk {i} ---")
        print(f" Fuente: {doc.metadata.get('source', 'N/A')}")
        print(f" Texto: {doc.page_content[:150]}...")

  return result['answer']

def main():
  """Flujo principal del script RAG"""
  print("🚀 Iniciando sistema RAG...\n")
  
  documents = load_all_documents("./docs")

  if not documents:
    print("❌ No se encontraron document en ./docs")
    return

  chunks = split_documents(documents)
  vector_store = load_or_create_vector_store(chunks) 
  rag_chain = create_qa_chain(vector_store)

  chat_history = []
  
  print("Escribe 'exit' para terminar.\n")

  while True:
    try:
      question = input("\n❓ Tu pregunta: ").strip()
    except (EOFEError, KeyboardInterrupt):
      print("\n👋 ¡Hasta luego!")
      break
    if question.lower() in ["salir", "exit", "quit", ""]:
      print("👋 ¡Hasta luego!")
      break

    answer = ask_question(rag_chain, question, chat_history)
    chat_history.append((question, answer))

if __name__ == "__main__":
  main()
