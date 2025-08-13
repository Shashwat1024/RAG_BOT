from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_chroma import Chroma
from uuid import uuid4
from dotenv import load_dotenv

# Import env
load_dotenv()

DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

# initiaing embedding model
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-large")

# initialise the vector store
vectore_store = Chroma(
    collection_name = "sample_collection",
    embedding_function = embeddings_model,
    persist_directory = CHROMA_PATH,
)

# Loading the PDF
loader = PyPDFDirectoryLoader(DATA_PATH)

raw_documents = loader.load()


# Splitting the document
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 300,
    chunk_overlap = 100,
    length_function = len,
    is_separator_regex = False,
)

# Creating the chunks
chunks = text_splitter.split_documents(raw_documents)

# creating unique ID's
uuids = [str(uuid4()) for _ in range(len(chunks))]

# adding chunks to vector store
vectore_store.add_documents(documents=chunks, ids=uuids)