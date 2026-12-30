from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline

# Load environment variables
load_dotenv()

# Connect to your document database
persistent_directory = "db/chroma_db"
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory=persistent_directory, embedding_function=embeddings)

# Set up AI model
model = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", dtype="auto")

# Store our conversation as messages
chat_history = []

def generate_reply(instructions, prompt, history=(), max_new_tokens=256):
    messages = [
        {"role": "system", "content": instructions},
        *history,
        {"role": "user", "content": prompt},
    ]
    result = model(messages, max_new_tokens=max_new_tokens, do_sample=False, return_full_text=False)
    return result[0]["generated_text"].strip()


def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")
    
    # Step 1: Make the question clear using conversation history
    if chat_history:
        # Ask AI to make the question standalone
        transcript = "\n".join(f"{msg['role']}: {msg['content']}" for msg in chat_history)
        rewritten = generate_reply(
            "Rewrite the follow-up as a standalone question. Replace vague references with names "
            "from the conversation. Output only a question, never an answer.",
            f"Conversation:\n{transcript}\nFollow-up: {user_question}\nStandalone question:",
            max_new_tokens=96,
        )
        search_question = rewritten if rewritten.endswith("?") else f"{chat_history[-2]['content']} {user_question}"
        print(f"Searching for: {search_question}")
    else:
        search_question = user_question
    
    # Step 2: Find relevant documents
    retriever = db.as_retriever(search_kwargs={"k": 6})
    docs = retriever.invoke(search_question)
    
    print(f"Found {len(docs)} relevant documents:")
    for i, doc in enumerate(docs, 1):
        # Show first 2 lines of each document
        lines = doc.page_content.split('\n')[:2]
        preview = '\n'.join(lines)
        print(f"  Doc {i}: {preview}...")
    
    # Step 3: Create final prompt
    context = "\n".join(f"- {doc.page_content}" for doc in docs)
    combined_input = f"""Based on the following documents, please answer this question: {user_question}

    Documents:
    {context}

    Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
    """
    
    # Step 4: Get the answer
    answer = generate_reply(
        "Use the conversation history to understand the question and the provided documents to answer it. "
        "Ignore citation and archive dates when identifying event dates.",
        combined_input,
        history=chat_history,
    )
    
    # Step 5: Remember this conversation
    chat_history.append({"role": "user", "content": user_question})
    chat_history.append({"role": "assistant", "content": answer})
    
    print(f"Answer: {answer}")
    return answer

# Simple chat loop
def start_chat():
    print("Ask me questions! Type 'quit' to exit.")
    
    while True:
        question = input("\nYour question: ")
        
        if question.lower() == 'quit':
            print("Goodbye!")
            break
            
        ask_question(question)

if __name__ == "__main__":
    start_chat()
