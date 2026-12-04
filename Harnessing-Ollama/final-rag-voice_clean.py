import ollama
import os
import datetime
from pathlib import Path

from langchain_community.document_loaders import PDFPlumberLoader

model = "llama3.2"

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

    # all_pages is used to build the vector database
    all_pages.extend(pages)

    # PART 1 — Optional LLM summary prompt (separate from RAG and voice output)
    # `text` is the first page's prompt input; that page is also in `all_pages`
    # for RAG. The generated `summary` is not used by RAG or voice output.
    text = pages[0].page_content
    #print(f"Text extracted from the PDF file '{pdf_file.name}':\n{text}\n")

    # This prompt generates a separate summary; the summary display below is disabled.
    prompt = f"""
    You are an AI assistant that helps with summarizing PDF documents.
    
    Here is the content of the PDF file '{pdf_file.name}':
    
    {text}
    
    Please summarize the content of this document in a few sentences.
    """

    # Send the prompt and get the response
    try:
        response = ollama.generate(model=model, prompt=prompt)
        summary = response.get("response", "")

        # print(f"Summary of the PDF file '{pdf_file.name}':\n{summary}\n")
    except Exception as e:
        print(
            f"An error occurred while summarizing the PDF file '{pdf_file.name}': {str(e)}"
        )

# PART 2
# Split and chunk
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


# PART 2A — Ollama/Nomic embeddings (computed but unused below)
ollama.pull("nomic-embed-text")


# Function to generate embeddings for text chunks
def generate_embeddings(text_chunks, model_name="nomic-embed-text"):
    embeddings = []
    for chunk in text_chunks:
        # Generate the embedding for each chunk
        embedding = ollama.embeddings(model=model_name, prompt=chunk)
        embeddings.append(embedding)
    return embeddings


# Each Ollama response contains a numeric `.embedding` vector in Nomic's vector
# space. This list is not passed to Chroma, so it does not power this app's search.
# Do not mix these vectors with another model's vectors: indexed documents and
# search queries must use the same embedding model/vector space.
texts = [chunk["text"] for chunk in metadata_text_chunks]
embeddings = generate_embeddings(texts)
# print(f"Embeddings: {embeddings}")

# end PART 2A

# PART 2B — Chroma's active embedding path (FastEmbed)
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

# A Document carries each chunk's text and metadata into Chroma.
docs = [
    Document(page_content=chunk["text"], metadata=chunk["metadata"])
    for chunk in metadata_text_chunks
]

# This is FastEmbed, not Ollama. Chroma uses it to embed these documents and
# later embeds retrieval queries with the same model, keeping vectors compatible.
# In the installed FastEmbed version, the default model is BAAI/bge-small-en-v1.5.
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

fastembedding = FastEmbedEmbeddings()
# Also for performance improvement, persist the vector database
vector_db_path = str(PROJECT_DIR / "db" / "vector_db")

vector_db = Chroma.from_documents(
    documents=docs,
    embedding=fastembedding,
    persist_directory=vector_db_path,
    # Ollama is an alternative, not an additional embedding path. If selected,
    # use it consistently for both indexed documents and search queries.
    # embedding=OllamaEmbeddings(model="nomic-embed-text"),
    collection_name="docs-local-rag",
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

# Chroma embeds retrieval queries with FastEmbed (BAAI/bge-small-en-v1.5).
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

# Voice output uses the RAG answer (`response`), not PART 1's PDF summary.
text_response = response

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
