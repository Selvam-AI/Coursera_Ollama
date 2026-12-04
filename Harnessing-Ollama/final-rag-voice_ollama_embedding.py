# Embedding model: Ollama nomic-embed-text (for documents and retrieval queries).
import ollama
import os
import datetime
import re
from pathlib import Path

from langchain_community.document_loaders import PDFPlumberLoader

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
pdf_files = sorted(DATA_DIR.glob("*.pdf"))

all_pages = []

for pdf_file in pdf_files:

    print(f"Processing PDF file: {pdf_file.name}")

    # Load the PDF file
    loader = PDFPlumberLoader(file_path=str(pdf_file))
    pages = loader.load_and_split()
    print(f"pages length: {len(pages)}")

    # Collect every PDF page for chunking and RAG indexing.
    all_pages.extend(pages)

# Split PDF pages into chunks for RAG.
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=300)

text_chunks = []
for page in all_pages:
    chunks = text_splitter.split_text(page.page_content)
    text_chunks.extend(chunks)

print(f"Number of text chunks: {text_chunks}")


# === Create Metadata for Text Chunks ===
# Example metadata management (customize as needed)
def add_metadata(chunks, doc_title):
    metadata_chunks = []
    for chunk in chunks:
        metadata = {
            "title": doc_title,
            "author": "US Business Bureau",  # Update based on document data
            "date": str(datetime.date.today()),
        }
        metadata_chunks.append({"text": chunk, "metadata": metadata})
    return metadata_chunks


# add metadata to text chunks
metadata_text_chunks = add_metadata(text_chunks, "BOI US FinCEN")
# pprint.pprint(f"metadata text chunks: {metadata_text_chunks}")


# Use Ollama's Nomic model for both document and query embeddings.
ollama.pull("nomic-embed-text")

# Chroma uses the same Ollama model to embed documents and retrieval queries.
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

# A Document carries each chunk's text and metadata into Chroma.
docs = [
    Document(page_content=chunk["text"], metadata=chunk["metadata"])
    for chunk in metadata_text_chunks
]

ollama_embedding = OllamaEmbeddings(model="nomic-embed-text")
# Keep this index separate from any existing FastEmbed index/vector space.
vector_db_path = str(PROJECT_DIR / "db" / "vector_db_nomic")

vector_db = Chroma.from_documents(
    documents=docs,
    embedding=ollama_embedding,
    persist_directory=vector_db_path,
    collection_name="docs-local-rag-nomic",
)


# Implement a Query Processing Muliti-query Retriever
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

# LLM from Ollama
local_model = "llama3.2"
llm = ChatOllama(model=local_model)

QUERY_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""You are an AI language model assistant. Your task is to generate five
    different versions of the given user question to retrieve relevant documents from
    a vector database. By generating multiple perspectives on the user question, your
    goal is to help the user overcome some of the limitations of the distance-based
    similarity search. Provide these alternative questions separated by newlines.
    Original question: {question}""",
)

# Chroma embeds retrieval queries with Ollama's nomic-embed-text model.
retriever = MultiQueryRetriever.from_llm(
    vector_db.as_retriever(), llm, prompt=QUERY_PROMPT
)

# RAG prompt
template = """Answer the question based ONLY on the following context:
{context}
Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)


chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

questions = """
by when should I file if my business was established in 2013?"""

#print((chain.invoke(questions)))
print(f"\nChain invoked here with question: {questions}")
response = chain.invoke(questions)

print(f"TALK TO THE MODEL block reached.\n")

## === TALK TO THE MODEL ===
from elevenlabs.client import ElevenLabs
from elevenlabs import play
from elevenlabs import stream
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"), override=True)

# Voice output uses the RAG answer (`response`).
# Limit the text sent to ElevenLabs to the first two sentences to reduce credit use.
sentences = re.split(r"(?<=[.!?])\s+", response.strip())
text_response = " ".join(sentences[:2])


api_key = os.getenv("ELEVENLABS_API_KEY")

print("Generate the audio stream begins here.")

# Generate the audio stream
voice_id = os.getenv("ELEVENLABS_VOICE_ID")
if not voice_id:
    raise RuntimeError("Set ELEVENLABS_VOICE_ID to a voice ID from your ElevenLabs account.")

print(f"Using voice ID: {voice_id}")

client = ElevenLabs(api_key=api_key)
audio_stream = client.text_to_speech.stream(
    voice_id=voice_id,
    text=text_response,
    model_id="eleven_turbo_v2",
)
# play(audio_stream)
stream(audio_stream)

# I had to install mpv for linux, audio player
# sudo apt update && sudo apt install mpv
