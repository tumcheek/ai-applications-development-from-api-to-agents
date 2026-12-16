import asyncio
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from openai import OpenAI
from pydantic import BaseModel, Field

from commons.constants import OPENAI_API_KEY, OPENAI_LUNA_MODEL, OPENAI_EMBEDDINGS_MODEL
from t6_grounding.user_service_client import UserServiceClient

#TODO: Info about app:
# HOBBIES SEARCHING WIZARD
# Searches users by hobbies and provides their full info in JSON format:
#   Input: `I need people who love to go to mountains`
#   Output:
#     ```json
#       "rock climbing": [{full user info JSON},...],
#       "hiking": [{full user info JSON},...],
#       "camping": [{full user info JSON},...]
#     ```
# ---
# 1. Since we are searching hobbies that persist in `about_me` section - we need to embed only user `id` and `about_me`!
#    It will allow us to reduce context window significantly.
# 2. Pay attention that every 5 minutes in User Service will be added new users and some will be deleted. We will at the
#    'cold start' add all users for current moment to vectorstor and with each user request we will update vectorstor on
#    the retrieval step, we will remove deleted users and add new - it will also resolve the issue with consistency
#    within this 2 services and will reduce costs (we don't need on each user request load vectorstor from scratch and pay for it).
# 3. We ask LLM make NEE (Named Entity Extraction) https://cloud.google.com/discover/what-is-entity-extraction?hl=en
#    and provide response in format:
#    {
#       "{hobby}": [{user_id}, 2, 4, 100...]
#    }
#    It allows us to save significant money on generation, reduce time on generation and eliminate possible
#    hallucinations (corrupted personal info or removed some parts of PII (Personal Identifiable Information)). After
#    generation we also need to make output grounding (fetch full info about user and in the same time check that all
#    presented IDs are correct).
# 4. In response we expect JSON with grouped users by their hobbies.
# ---
# This sample is based on the real solution where one Service provides our Wizard with user request, we fetch all
# required data and then returned back to 1st Service response in JSON format.
# ---
# Useful links:
# Chroma DB: https://docs.langchain.com/oss/python/integrations/vectorstores/index#chroma
# Document#id: https://docs.langchain.com/oss/python/langchain/knowledge-base#1-documents-and-document-loaders
# ---
# TASK:
# Implement such application as described on the `flow.png` with adaptive vector based grounding and 'lite' version of
# output grounding (verification that such user exist and fetch full user info)

SYSTEM_PROMPT = """You are a RAG-powered assistant that groups users by their hobbies.

## Flow:
Step 1: User will ask to search users by their hobbies etc.
Step 2: Will be performed search in the Vector store to find most relevant users.
Step 3: You will be provided with CONTEXT (most relevant users, there will be user ID and information about user), and 
        with USER QUESTION.
Step 4: You group by hobby users that have such hobby and return response according to Response Format

"""

USER_PROMPT = """##RAG CONTEXT:
{context}

##USER QUESTION: 
{query}"""


class GroupingResult(BaseModel):
    hobby: str = Field(description="Hobby. Example: football, painting, horsing, photography, bird watching...")
    user_ids: list[int] = Field(description="List of user IDs that have hobby requested by user.")


class GroupingResults(BaseModel):
    grouping_results: list[GroupingResult] = Field(description="List matching search results.")


def format_user_document(user: dict[str, Any]) -> str:
    return f"User:\n id: {user.get('id')},\nAbout user: {user.get('about_me')}\n"

def _convert_users_to_documents(users: list[dict]) -> list[Document]:
    documents = []
    for user in users:
        documents.append(
            Document(
                id=user.get("id"),
                page_content=format_user_document(user),
                metadata={"user_id": user.get("id")},
            )
        )
    return documents

class UserRAG:
    def __init__(self, embeddings: OpenAIEmbeddings, user_service: UserServiceClient):
        self._embeddings = embeddings
        self._llm_client = OpenAI(api_key=OPENAI_API_KEY)
        self._vectorstore = Chroma(
            collection_name="example_collection",
            embedding_function=self._embeddings,
            persist_directory="./chroma_langchain_db",
        )
        self._user_service = user_service

    async def __aenter__(self):
        print("🔎 Loading all users...")
        users = self._user_service.get_all_users()
        documents = _convert_users_to_documents(users)

        await self._seed_vectorstore(documents)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _seed_vectorstore(self, documents: list[Document], batch_size: int = 100):
        batches = [documents[i : i + batch_size] for i in range(0, len(documents), batch_size)]
        tasks = [self._vectorstore.aadd_documents(batch) for batch in batches]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        errors_number = 0

        for result in results:
            if isinstance(result, Exception):
                errors_number += 1
        if errors_number > 0:
            print(f"Errors occured in {errors_number}/{len(results)} cases")
        print("Chroma db setup finished")

    async def _update_vectorstore(self, batch_size: int = 100):
        vectorstore_data = self._vectorstore.get(include=[])
        vectorstore_ids = vectorstore_data.get("ids", [])
        users = self._user_service.get_all_users()
        documents = _convert_users_to_documents(users)
        if not vectorstore_ids:
            print("Vector is empty. Seeding vectorstore...")
            await self._seed_vectorstore(documents, batch_size)
        else:
            vectorstore_ids = {str(item_id) for item_id in vectorstore_ids}
            new_ids = set(map(lambda doc: str(doc.id), documents))
            ids_to_delete = vectorstore_ids - new_ids
            ids_to_add = new_ids - vectorstore_ids
            if ids_to_add:
                docs_to_add = list(filter(lambda doc: str(doc.id) in ids_to_add, documents))
                await self._seed_vectorstore(docs_to_add)
            if ids_to_delete:
                await self._vectorstore.adelete(list(ids_to_delete))

    async def retrieve_context(self, query: str, k: int = 10, score: float = 0.1) -> str:
        print("Updating vectorsote")
        await self._update_vectorstore()
        print("Retrieving context...")
        relevant_context = await self._vectorstore.asimilarity_search_with_relevance_scores(
            query=query, k=k, score_threshold=score
        )
        context_parts = []
        for doc, doc_score in relevant_context:
            context_parts.append(doc.page_content)
            print(f"Document score:{doc_score}")
        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        return USER_PROMPT.format(context=context, query=query)

    def generate_answer(self, augmented_prompt: str) -> Optional[GroupingResults]:
        system_message = {"role": "system", "content": SYSTEM_PROMPT}
        user_input = {"role": "user", "content": augmented_prompt}
        messages = [system_message, user_input]

        response = self._llm_client.beta.chat.completions.parse(
            model=OPENAI_LUNA_MODEL,
            temperature=0.0,
            reasoning_effort="none",
            messages=messages,
            response_format=GroupingResults,
        )

        content_answer = response.choices[0].message.parsed
        return content_answer


class LLMAnswerValidator:
    def __init__(self, user_service_client: UserServiceClient):
        self._user_service_client = user_service_client

    async def validate(self, llm_answer: Optional[GroupingResults]) -> Optional[dict]:
        if not llm_answer:
            return None

        verified_results = {}
        for result in llm_answer.grouping_results:
            verified_results[result.hobby] = await self._validate_users_ids(result.user_ids)

        return verified_results

    async def _validate_users_ids(self, users_ids: list[str]) -> list[dict]:
        users = []
        tasks = [self._user_service_client.get_user(user_id) for user_id in users_ids]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if not isinstance(result, Exception):
                users.append(result)
        return users




async def main():
    user_service = UserServiceClient()
    embeddings = OpenAIEmbeddings(
        model=OPENAI_EMBEDDINGS_MODEL,
        api_key=OPENAI_API_KEY,
        dimensions=384,
    )
    validator = LLMAnswerValidator(user_service)
    async with UserRAG(embeddings, user_service) as rag:
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break
            context = await rag.retrieve_context(user_question)
            augmented_prompt = rag.augment_prompt(user_question, context)
            answer = rag.generate_answer(augmented_prompt)
            validated_answer = await validator.validate(answer)
            print(validated_answer)



asyncio.run(main())
