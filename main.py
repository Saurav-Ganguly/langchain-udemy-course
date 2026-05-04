from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10  # Prevent infinite loops in agentic reasoning
MODEL = 'qwen3.5:4b'  # Local Ollama model for fast iteration

def main ():
    chat = init_chat_model(model=MODEL)
    
# tools
@tool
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

@tool    
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply discount tier to a price and return the final price.
    
    Args:
        price: The price of the product.
        discount_tier: The discount tier to apply. Avilable tiers are 'bronze', 'silver', and 'gold'.
    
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
    

# Agent Loop - ReAct pattern: reason about task, select tool, observe result
@traceable(name="agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}
    llm = init_chat_model(model=f"ollama:{MODEL}", temperature=0, think=False)
    llm_with_tools = llm.bind_tools(tools)
    # ReAct pattern: enforce explicit tool usage to prevent hallucination
    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant."
                "You have access to a product catalog tool"
                "and a discount tool."
                "STRICT RULES - you must follow these exatly: \n"
                "1. NEVER guess or assume any product prices.\n"
                "2. You MUST call get_product_price first to get the real price.\n"
                "3. You MUST call apply_discount after getting the price. NEVER do math on your own\n"
                "4. If the user does not specify a discount tier, ask them which one they would like to apply. DO NOT ASSUME.\n"
            )
        ),
        HumanMessage(content=question)
    ]

    # Agent loop: invoke LLM, process tool calls, append results to messages
    for iteration in range(MAX_ITERATIONS + 1):
        print(f"=== Iteration {iteration} ===")

        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        tool_calls = ai_message.tool_calls

        # No tool calls = model reached conclusion
        if not tool_calls:
            final_answer = ai_message.content
            print(f"\nFinal Answer : {final_answer}")
            return final_answer

        # Execute first tool call only (enforce sequential reasoning)
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")
        
        print(f'[Tool Selected] {tool_name} with args {tool_args}')

        tool_to_use = tools_dict.get(tool_name)
        
        if tool_to_use is None:
            raise ValueError(f'Tool {tool_name} not found')
        
        tool_result = tool_to_use.invoke(tool_args)

        print(f'[Tool Result] {tool_result}')
        # Append tool result to conversation for next iteration
        messages.append(ToolMessage(content=str(tool_result), tool_call_id=tool_call_id))

    print("ERROR : Max iterations reached without a final answer")

    
# Entry point - tests agent's ability to chain multiple tool calls
if __name__ == "__main__":
    print('Hello langchain agent!!')
    print()
    result = run_agent("What is the price of a watch after applying gold discount?")
    print('Final answer: ', result)
    
