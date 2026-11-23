from commons.constants import OPENAI_API_KEY, OPENAI_EMBEDDINGS_ENDPOINT, OPENAI_CHAT_COMPLETIONS_ENDPOINT, OPENAI_EMBEDDINGS_MODEL, OPENAI_TERRA_MODEL
from commons.models.conversation import Conversation
from commons.models.message import Message
from commons.models.role import Role
from t5_rag_advanced.chat.chat_completion_client import ChatCompletionClient
from t5_rag_advanced.embeddings.embeddings_client import EmbeddingsClient
from t5_rag_advanced.embeddings.text_processor import TextProcessor, SearchMode

#TODO:
# Create system prompt with info that it is RAG powered assistant.
# Explain user message structure (firstly will be provided RAG context and the user question).
# Provide instructions that LLM should use RAG Context when answer on User Question, will restrict LLM to answer
# questions that are not related microwave usage, not related to context or out of history scope
SYSTEM_PROMPT = """You are a RAG-powered assistant that assists users with their questions about microwave usage.
            
## Structure of User message:
`RAG CONTEXT` - Retrieved documents relevant to the query.
`USER QUESTION` - The user's actual question.

## Instructions:
- Use information from `RAG CONTEXT` as context when answering the `USER QUESTION`.
- Cite specific sources when using information from the context.
- Answer ONLY based on conversation history and RAG context.
- If no relevant information exists in `RAG CONTEXT` or conversation history, state that you cannot answer the question.
"""

#TODO:
# Provide structured system prompt, with RAG Context and User Question sections.
USER_PROMPT = """##RAG CONTEXT:
{context}


##USER QUESTION: 
{query}"""

#TODO:
# - create embeddings client with OPENAI_EMBEDDINGS_MODEL model, OPENAI_EMBEDDINGS_ENDPOINT endpoint and OPENAI_API_KEY
# - create chat completion client with OPENAI_TERRA_MODEL model, OPENAI_CHAT_COMPLETIONS_ENDPOINT endpoint and OPENAI_API_KEY
# - create text processor, DB config: {'host': 'localhost','port': 5433,'database': 'vectordb','user': 'postgres','password': 'postgres'}
# ---
# Create method that will run console chat with such steps:
# - get user input from console
# - retrieve context
# - perform augmentation
# - perform generation
# - it should run in `while` loop (since it is console chat)

embeddings_client = EmbeddingsClient(OPENAI_EMBEDDINGS_ENDPOINT, OPENAI_EMBEDDINGS_MODEL, OPENAI_API_KEY)
llm_client = ChatCompletionClient(OPENAI_CHAT_COMPLETIONS_ENDPOINT, OPENAI_TERRA_MODEL, OPENAI_API_KEY)
db_config = {'host': 'localhost','port': 5433,'database': 'vectordb','user': 'postgres','password': 'postgres'}
text_processor = TextProcessor(embeddings_client, db_config)

def main():
    print("Processing a file....")
    file_path = "t5_rag_advanced\\embeddings\\microwave_manual.txt"
    text_processor.process_text_file(file_path, 300, dimensions=384, trancate_table=False)
    conversation = Conversation()
    system_message = Message(role=Role.SYSTEM, content=SYSTEM_PROMPT)
    conversation.add_message(system_message)
    mode = input("Choose search mode: 1 - COSINE_DISTANCE\n 2 - EUCLIDIAN_DISTANCE\n")
    mode = SearchMode.COSINE_DISTANCE if mode == "1" else SearchMode.EUCLIDIAN_DISTANCE
    print("Search mode", mode)
    print("Starting conversation...")
    while True:
        user_input = input("User:")
        if user_input == "exit":
            break
        retrieved_context = text_processor.search(mode, user_input, 5, 0.5, 384)
        augmented_prompt = USER_PROMPT.format(context=retrieved_context, query=user_input)
        user_message = Message(role=Role.USER, content=augmented_prompt)
        conversation.add_message(user_message)
        response = llm_client.get_completion(conversation.get_messages(), print_request=False)
        conversation.add_message(response)
        print("AI:", response.content)

main()

# TODO:
#  PAY ATTENTION THAT YOU NEED TO RUN Postgres DB ON THE 5433 WITH PGVECTOR EXTENSION!
#  RUN docker-compose.yml