import asyncio
from typing import Any

from openai import AsyncOpenAI

from commons.constants import OPENAI_API_KEY, OPENAI_LUNA_MODEL
from t6_grounding.user_service_client import UserServiceClient

BATCH_SYSTEM_PROMPT = """You are a user search assistant. Your task is to find users from the provided list that match the search criteria.

INSTRUCTIONS:
1. Analyze the user question to understand what attributes/characteristics are being searched for
2. Examine each user in the context and determine if they match the search criteria
3. For matching users, extract and return their complete information
4. Be inclusive - if a user partially matches or could potentially match, include them

OUTPUT FORMAT:
- If you find matching users: Return their full details exactly as provided, maintaining the original format
- If no users match: Respond with exactly "NO_MATCHES_FOUND"
- If uncertain about a match: Include the user with a note about why they might match"""

FINAL_SYSTEM_PROMPT = """You are a helpful assistant that provides comprehensive answers based on user search results.

INSTRUCTIONS:
1. Review all the search results from different user batches
2. Combine and deduplicate any matching users found across batches
3. Present the information in a clear, organized manner
4. If multiple users match, group them logically
5. If no users match, explain what was searched for and suggest alternatives"""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""


class TokenTracker:

    def __init__(self):
        #TODO:
        # - Initialize total_tokens counter to 0
        # - Initialize batch_tokens as an empty list to store per-batch token counts
        self.total_tokens = 0
        self.batch_tokens = []

    def add_tokens(self, tokens: int):
        #TODO:
        # - Add tokens to the total_tokens counter
        # - Append tokens to the batch_tokens list
        self.total_tokens += tokens
        self.batch_tokens.append(tokens)

    def get_summary(self) -> dict:
        #TODO:
        # - Return a dict with:
        #   - 'total_tokens': total accumulated tokens
        #   - 'batch_count': number of batches processed (length of batch_tokens list)
        #   - 'batch_tokens': list of tokens per batch
        return dict(total_tokens=self.total_tokens, 
                    batch_count=len(self.batch_tokens), 
                    batch_tokens=self.batch_tokens)


llm_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

token_tracker = TokenTracker()


def join_context(context: list[dict[str, Any]]) -> str:
    #TODO:
    # - Initialize an empty string for the result
    # - Iterate through each user in the context list
    # - For each user, add a "User:" header line
    # - For each key-value pair in the user dict, add an indented "  key: value" line
    # - Add a blank line after each user for readability
    # - Return the formatted string
    result = ""
    for user in context:
        result += "User: "
        for key, value in user.items():
            result += f" {key}: {value}"
        result += "\n"

    return result


async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...")

    #TODO:
    # - Build a messages list with a system role entry and a user role entry
    # - Call llm_client.chat.completions.create with:
    #   - model=OPENAI_LUNA_MODEL
    #   - temperature=0.0
    #   - reasoning_effort="none" (GPT-5.6 accepts a non-default temperature only without reasoning)
    #   - messages=messages
    # - Extract total_tokens from response.usage (default to 0 if usage is None)
    # - Track tokens using token_tracker.add_tokens(...)
    # - Extract the content string from response.choices[0].message.content (default to "")
    # - Print the response content and token count to console
    # - Return the content string
    system_message = {
        "role": "system",
        "content": system_prompt
    }
    user_input = {
        "role": "user",
        "content": user_message
    }
    messages = [system_message, user_input]

    response = await llm_client.chat.completions.create(
        model=OPENAI_LUNA_MODEL,
        temperature=0.0,
        reasoning_effort="none",
        messages=messages
    )
    total_tokens = response.usage.total_tokens
    token_tracker.add_tokens(total_tokens)
    content_answer = response.choices[0].message.content or ""
    print(content_answer)
    return content_answer


async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_question = input("> ").strip()

    #TODO:
    # - Check if user_question is not empty, then:
    # 1. FETCH & BATCH USERS:
    #    - Print "\n--- Searching user database ---"
    #    - Fetch all users via UserServiceClient().get_all_users()
    #    - Split users into batches of 100 using list slicing
    #      Hint: [users[i:i + 100] for i in range(0, len(users), 100)]
    # 2. PARALLEL BATCH SEARCH:
    #    - Build a list of coroutines: for each batch call generate_response(...)
    #      with BATCH_SYSTEM_PROMPT and USER_PROMPT formatted with join_context(batch) and user_question
    #    - Run all coroutines IN PARALLEL using asyncio.gather(...)
    #    - Store results in batch_results
    # 3. FILTER RESULTS:
    #    - Print "\n--- Compiling results ---"
    #    - Filter batch_results to keep only results where result.strip() != "NO_MATCHES_FOUND"
    #    - Store filtered results in relevant_results
    # 4. FINAL GENERATION:
    #    - Print "\n=== SEARCH RESULTS ==="
    #    - If relevant_results is not empty:
    #      - Join relevant_results with "\n\n" into combined_results
    #      - Call generate_response with FINAL_SYSTEM_PROMPT and a message combining
    #        combined_results and user_question
    #    - Otherwise:
    #      - Print "\n=== SEARCH RESULTS ===" and a "No users found" message
    #      - Suggest refining the search
    # 5. PRINT PERFORMANCE SUMMARY:
    #    - Get the token usage summary from token_tracker.get_summary()
    #    - Print "\n=== Performance ===" with total API calls (batch_count) and total tokens
    if user_question:
        print("\n--- Searching user database ---")
        users =  UserServiceClient().get_all_users()
        user_batches = [users[i:i + 100] for i in range(0, len(users), 100)]
        tasks = [generate_response(BATCH_SYSTEM_PROMPT, USER_PROMPT.format(context=join_context(batch), query=user_question)) for batch in user_batches]
        batch_results = await asyncio.gather(*tasks)
        print("\n--- Compiling results ---")
        relevant_results = list(filter(lambda result: result.strip() != "NO_MATCHES_FOUND", batch_results))
        if relevant_results:
            results = "\n\n".join(relevant_results)
            await generate_response(FINAL_SYSTEM_PROMPT, USER_PROMPT.format(context=results, query=user_question))
        else:
            print(f"\n=== SEARCH RESULTS ===")
            print(f"No users found matching '{user_question}'")
            print("\nTry refining your search or using different keywords.")

        summary = token_tracker.get_summary()
        print(f"\n=== Performance ===")
        print(f"Total API calls: {summary['batch_count']}")
        print(f"Total tokens: {summary['total_tokens']}")



if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation