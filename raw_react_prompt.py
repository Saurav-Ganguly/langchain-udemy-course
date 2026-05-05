import re #regular expressions
import inspect #inspect module to get information about objects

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
tools = {
    "get_product_price" : get_product_price,
    "apply_discout" : apply_discount,
}

def get_tool_description(tools_dict):
    """Get description of a tool."""
    description = []
    for tool_name, tool_function in tools_dict.items():
        #__wrapped__ bypassed the decorate warppers (eg @tracable adds ** to the function name)
        func = getattr(tool_function, '__wrapped__', tool_function)
        signature = inspect.signature(func)
        docstring = inspect.getdoc(func)
        description.append(f"{tool_name}: {signature} | {docstring}")
    
    return "\n".join(description)

tool_descriptions = get_tool_description(tools_dict=tools)
tool_names = ", ".join(tools_dict.keys())

react_prompt = f"""
Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {question}
Thought:""
"""
# LLM call with function calling enabled (tool use)
@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(model, messages, options):
    """Call Ollama model with tools available for function calling."""
    return ollama.chat(model= model, messages= messages, options=options)

# Main agent loop implementing ReAct pattern:
# Reason (think) -> Act (call tool) -> Observe (get result) -> Repeat
@traceable(name="LangChain Agent Loop", run_type="chain")
def run_agent(question: str):

    print(f"*** Question: {question} ***")

    prompt = react_prompt.format(question=question)
    scratchpad = ""

    # Loop: Ask LLM, get tool calls, execute, add results, repeat
    for iteration in range(MAX_ITERATIONS + 1):
        print(f"=== Iteration {iteration} ===")
        full_prompt = prompt + "\n" + scratchpad

        # Ask LLM what to do next (reason phase)
        response = ollama_chat_traced(
            model=MODEL,
            messages=[
                {
                    "role" : "user",
                    "content" : full_prompt
                }
            ],
            options={
                "stop": ["\nObservation"],
                "temperature": 0
            }
        )
        
        output = response.message.content
        
        print(f'LLM Output:\n{output}')

        
        final_answer_match = re.search(r'Final Answer:\s*(.+)', output)
        
        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print(f"\nFinal Answer : {final_answer}")
            return final_answer
        
        print("Looking for action and action input in llm output")

        action_match = re.search(r'Action:\s*(.+)', output)
        action_input_match = re.search(r'Action Input:\s*(.+)', output)
      
        if not (action_match and action_input_match):
            raise ValueError("LLM response does not contain valid action and action input")
        
        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()
            
        print(f"tool selected : {tool_name} with args: {tool_input_raw}")

        # split comma-seperated args : strip key = prefix if LLM outputs key=value format

        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip("'\"") for x in raw_args]
        
        print(f"tool executing : {tool_name} with args: {args}")

        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use not in tools:
            observation = f'Tool {tool_name} not found. Avilable tools: {list[str](tools.keys())}'
        else:
            observation = str(tools(tool_name)(*args))

        print(f"*** OBSERVATION: {observation} ***")
        scratchpad += f"\n"   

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