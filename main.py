# RAG (Retrieval-Augmented Generation) Pipeline using LangChain
# Demonstrates two approaches: Manual chain and LCEL (LangChain Expression Language)

import os
from dotenv import load_dotenv
from operator import itemgetter

# LangChain core components
from langchain_core.prompts import ChatPromptTemplate  # Template for formatting prompts
from langchain_core.messages import HumanMessage  # Message format for chat models
from langchain_openrouter import ChatOpenRouter  # LLM interface to OpenRouter API
from langchain_pinecone import PineconeVectorStore  # Vector store for Pinecone
from embeddings import OpenRouterEmbeddings  # Custom embedding class using OpenRouter
from langchain_core.output_parsers import StrOutputParser  # Converts LLM output to string
from langchain_core.runnables import RunnablePassthrough  # Passes input through unchanged (for LCEL)

# Load environment variables (API keys, etc.)
load_dotenv()

print("Initializing components...")

# Initialize embeddings: Converts text to 2048-dimensional vectors using OpenRouter's Llama model
embeddings = OpenRouterEmbeddings()

# Initialize LLM: DeepSeek model via OpenRouter. temperature=0 means deterministic (no randomness)
llm = ChatOpenRouter(
    model="deepseek/deepseek-v4-flash",
    temperature=0,  # Deterministic output
)

# Connect to Pinecone vector database where documents are stored
vectorStore = PineconeVectorStore(
    index_name="rag-2048",  # Index name (1024 dimensions from nvidia embedding model)
    embedding=embeddings,  # Use same embeddings for consistency
)

# Create retriever: Will fetch top 3 most similar documents when queried
# This is the "Retrieval" part of RAG (Retrieval-Augmented Generation)
retriever = vectorStore.as_retriever(search_kwargs={"k": 3})

# Prompt template: Defines structure for LLM input
# Variables {context} and {question} will be filled in dynamically
prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based on the context provided.

    Context: {context}
    Question: {question}

    Provide a detailed answer.
    """
)

def format_docs(docs):
    """
    Helper function: Converts list of retrieved documents into a single string.
    Takes: list of Document objects from retriever
    Returns: Single string with documents separated by double newlines
    """
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_without_lcel(query: str):
    """
    Manual RAG pipeline without LCEL.
    Shows explicit step-by-step flow - easier to understand but more boilerplate.

    Steps:
    1. Retrieve similar documents from Pinecone using the query
    2. Format those documents into a single context string
    3. Fill prompt template with context + question
    4. Send to LLM for response
    5. Extract content from response
    """
    # Step 1: Retrieve top 3 most similar documents from vector store
    docs = retriever.invoke(query)

    # Step 2: Convert list of documents into formatted context string
    context = format_docs(docs)

    # Step 3: Fill prompt template with retrieved context and user question
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Send to LLM and get response
    response = llm.invoke(messages)

    # Step 5: Extract just the text content from the response object
    return response.content

def create_retrieva_chain_with_lcel():
    '''
    Create a retrieval chain using LCEL (LangChain Expression Language).
    LCEL = Declarative way to compose components using pipe (|) operator.
    More concise than manual approach, but syntax can be confusing.

    Pipeline breakdown (left to right):
    1. RunnablePassthrough.assign() - Pass input through but ADD a new field
    2. | prompt_template - Format the data into a prompt
    3. | llm - Send prompt to LLM
    4. | StrOutputParser() - Extract string output

    The tricky part: RunnablePassthrough.assign(context = ...)
    This takes input {"question": "..."} and ADDS a "context" field to it
    before passing to next step in the pipeline.
    '''

    # LCEL chain using pipe (|) operator to compose components
    retriveal_chain = (
        # RunnablePassthrough.assign() keeps the input AND adds new fields
        RunnablePassthrough.assign(
            # Create "context" field by:
            # - itemgetter("question"): Extract question from input dict
            # - | retriever: Search vector store for similar documents
            # - | format_docs: Convert documents to formatted string
            context=itemgetter("question") | retriever | format_docs
        )
        # Now we have: {"question": "...", "context": "..."} - use both in template
        | prompt_template
        # Template creates messages, send to LLM
        | llm
        # LLM returns AIMessage object, extract just the text content
        | StrOutputParser()
    )

    return retriveal_chain

if __name__ == "__main__":
    # Test question to compare RAG vs non-RAG approaches
    question = "What is LLM wiki?"

    # ===== SCENARIO 1: LLM WITHOUT RAG =====
    # Just send the question to LLM without any context
    print('----------------------------------------------------')
    print("without rag the answer is .....")
    print('----------------------------------------------------')
    without_rag_response = llm.invoke([HumanMessage(content=question)])
    print(without_rag_response.content)

    # ===== SCENARIO 2: RAG WITHOUT LCEL =====
    # Manual step-by-step approach (easier to understand)
    print('----------------------------------------------------')
    print("\n\nwith lanGchin RAG PIPELINE without LCEL the answer is .....")
    print('----------------------------------------------------')
    with_rag_response = retrieval_chain_without_lcel(question)
    print(with_rag_response)

    # ===== SCENARIO 3: RAG WITH LCEL =====
    # Declarative/functional approach (more concise but harder to read)
    print('----------------------------------------------------')
    print("\n\nwith lanGchin RAG PIPELINE with LCEL the answer is .....")
    print('----------------------------------------------------')
    # Create the LCEL chain
    chain_with_lcel = create_retrieva_chain_with_lcel()
    # Invoke with dict containing the question: {"question": "..."}
    # The chain will automatically extract question, fetch context, and generate answer
    with_rag_response = chain_with_lcel.invoke({"question": question})
    print(with_rag_response)
