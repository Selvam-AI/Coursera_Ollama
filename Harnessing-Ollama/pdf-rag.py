## 1. Ingest PDF Files
# 2. Extract Text from PDF Files and split into small chunks
# 3. Send the chunks to the embedding model
# 4. Save the embeddings to a vector database
# 5. Perform similarity search on the vector database to find similar documents
# 6. retrieve the similar documents and present them to the user

## run pip install -r requirements.txt to install the required packages

import os
import sys
import ollama
from pathlib import Path

os.environ["UNSTRUCTURED_DISABLE_NOTICE"]="1"

from langchain_community.document_loaders import UnstructuredPDFLoader

# Local PDF file uploads
doc_path = Path(__file__).resolve().parent / "data" / "BOI.pdf"
model = "llama3.2"

if doc_path:
    loader = UnstructuredPDFLoader(file_path=str(doc_path), language="eng")
    data = loader.load()
    print("loading is successful")
else:
    print("upload a pdf file")
    sys.exit(0)

content = data[0].page_content

# Preview first page
print(content[:100])

# ==== End of PDF Ingestion ====

# ==== Extract Text from PDF Files and Split into Small Chunks ====
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# Split and chunk
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=300)
chunks = text_splitter.split_documents(data)
print("Splitting done.")
#print(f"Number of chunks :{len(chunks)}")
#print(f"Example of chunk: {chunks[0]}")

# ===== Add to vector database ===
print("pulling nomic-embed-text...")
ollama.pull("nomic-embed-text")
print("done. Now adding chunks to vector database...")

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=OllamaEmbeddings(model="nomic-embed-text"),
    collection_name="simple-rag",
)

print("Adding chunks to vector database is done.")

## === Retrieval ===
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_ollama import ChatOllama

from langchain_core.runnables import RunnablePassthrough
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

# set up our model to use
llm = ChatOllama(model=model)

# a simple technique to generate multiple questions from a single question and then retrieve documents
# based on those questions, getting the best of both worlds.
QUERY_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""You are an AI language model assistant. Your task is to generate five
    different versions of the given user question to retrieve relevant documents from
    a vector database. By generating multiple perspectives on the user question, your
    goal is to help the user overcome some of the limitations of the distance-based
    similarity search. Provide these alternative questions separated by newlines.
    Original question: {question}""",
)

# MultiQueryRetriever applied on user query
retriever = MultiQueryRetriever.from_llm(
    vector_db.as_retriever(), llm, prompt=QUERY_PROMPT
)

# RAG prompt
template="""Answer the question based ONLY on the following context:
{context}
Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

print("Pass in prompt, with llm and StrOutPutParser for clean output through a chain...")
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
#ques = "how to report BOI?"
#ques = "what is the document about?"
ques = "what are the main points as a business owner I should be aware of?"
res = chain.invoke(input=ques)
print("done. see response below.")

print(res)


