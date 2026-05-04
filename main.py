import ollama
from langsmith import traceable

# Agent control
MAX_ITERATIONS = 10  # Prevent infinite loops
MODEL = "qwen3.5:4b"  # Local LLM model via Ollama

# Tool: Look up product price in catalog
@traceable(name="tool")
def get_product_price(name: str) -> float:
    """Look up the price of a product in the catalog.

    Args:
        name: The name of the product.

    Returns:
        The price of the product.

    """
    print(f"*** Searching product catalog for {name}... ***")
    prices = {"watch":100, "shoe": 50}
    return prices.get(name, 0)

# Tool: Apply discount to a price
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply discount tier to a price and return the final price.

    Args:
        price: The price of the product.
        discount_tier: The discount tier to apply. Available tiers are 'bronze', 'silver', and 'gold'.

    Returns:
        The final price after discount.
    """
    print(f"*** Applying discount tier {discount_tier} to {price}... ***")
    if discount_tier == "bronze":
        discount = 0.05
    elif discount_tier == "silver":
        discount = 0.1
    elif discount_tier == "gold":
        discount = 0.2
    else:
        discount = 0.0
    print(f"*** Applying {discount * 100}% discount to {price}... ***")
    return round (price * (1 - discount), 2)

# Tool definitions in OpenAI function format for LLM to understand and call
# Each tool has name, description, and parameter schema
tools_for_llm = [
    {
        "type" : 'function',
        "function" : {
            "name" : 'get_product_price',
            "description" : "Look up the price of a product in the catalog.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "name" : {
                        "type" : "string",
                        "description" : "The name of the product."
                    }
                },
                "required" : ["name"]
            }
        }
    },
    {
        "type" : 'function',
        "function" : {
            "name" : 'apply_discount',
            "description" : "Apply discount tier to a price and return the final price.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "price" : {
                        "type" : "number",
                        "description" : "The price of the product."
                    },
                    "discount_tier" : {
                        "type" : "string",
                        "description" : "The discount tier to apply. Available tiers are 'bronze', 'silver', and 'gold'."
                    }
                },
                "required" : ["price", "discount_tier"]
            }
        }
    }
]

# LLM call with function calling enabled (tool use)
@traceable(name="LangChain Agent Loop", run_type="llm")
def ollama_chat_traced(messages):
    """Call Ollama model with tools available for function calling."""
    return ollama.chat(messages=messages, model=MODEL, tools=tools_for_llm, stream=False)

# Main agent loop implementing ReAct pattern:
# Reason (think) -> Act (call tool) -> Observe (get result) -> Repeat
@traceable(name="LangChain Agent Loop", run_type="chain")
def run_agent(question: str):
    """Run ReAct agent loop to answer user question using tools."""

    # Map tool names to actual Python functions
    tools_dict = {
        "get_product_price" : get_product_price,
        "apply_discount" : apply_discount
    }

    # Initialize conversation with system prompt and user question
    messages = [
        {
            "role" : 'system',
            'content': (
                "You are a helpful assistant."
                "You have access to a product catalog tool"
                "and a discount tool."
                "STRICT RULES - you must follow these exactly: \n"
                "1. NEVER guess or assume any product prices.\n"
                "2. You MUST call get_product_price first to get the real price.\n"
                "3. You MUST call apply_discount after getting the price. NEVER do math on your own\n"
                "4. If the user does not specify a discount tier, ask them which one they would like to apply. DO NOT ASSUME.\n"
            )
        },
        {
            "role" : 'user',
            'content': question
        }
    ]

    # Loop: Ask LLM, get tool calls, execute, add results, repeat
    for iteration in range(MAX_ITERATIONS + 1):
        print(f"=== Iteration {iteration} ===")

        # Ask LLM what to do next (reason phase)
        response = ollama_chat_traced(messages=messages)
        ai_message = response.message

        # Add LLM response to conversation history
        messages.append(ai_message)

        # Check if LLM wants to call any tools
        tool_calls = ai_message.tool_calls

        # If no tool calls, LLM has reached final answer
        if not tool_calls:
            final_answer = ai_message.content
            print(f"\nFinal Answer : {final_answer}")
            return final_answer

        # Execute the first tool call (act phase)
        tool_call = tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments

        print(f'[Tool Selected] {tool_name} with args {tool_args}')

        # Get the actual Python function
        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f'Tool {tool_name} not found')

        # Execute tool and get result (observe phase)
        tool_result = tool_to_use(**tool_args)

        print(f'[Tool Result] {tool_result}')

        # Add tool result back to conversation so LLM can see it
        messages.append(
            {
                "role" : "tool",
                "content" : str(tool_result),
            }
        )
        # Loop continues: LLM reasons about result and decides next action

    print("ERROR : Max iterations reached without a final answer")

# Entry point - demonstrates agent chaining multiple tool calls
# User asks question -> Agent calls get_product_price -> Agent calls apply_discount -> Agent returns final answer
if __name__ == "__main__":
    print('Hello langchain agent!!')
    print()
    result = run_agent("What is the price of a watch after applying gold discount?")
    print('Final answer: ', result)