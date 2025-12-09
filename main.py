from langchain_core.messages import HumanMessage 
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
import time

load_dotenv()

@tool
def calculator(a: float, b: float) -> str:
    """USEFUL FOR PERFORMING BASIC ARITHMETIC CALCULATIONS WITH NUMBERS"""
    print("Tool has been called.")
    return f"The sum of {a} and {b} is {a + b}"
    
@tool
def say_hello(name: str) -> str:
    """USEFUL FOR GREETING USER"""
    print("Tool has been called.")
    return f"Hello {name}, I hope you are ok today!"

def main():
    model = ChatOpenAI(temperature=0)

    # Note: If tools is empty, the agent won't be able to "think" or act.
    # It will just forward the message to the model for a chat response.
    tools = [calculator, say_hello]
    agent_executor = create_react_agent(model, tools)

    # 1. 🆕 Initialize the history list
    chat_history = [] 

    print("Welcome! I'm your AI Assistant. Type 'quit' to exit.")
    print("You can ask me to perform calculations or chat with me.")

    while True:
        user_input = input("\nYou: ").strip() 

        if user_input.lower() == "quit": 
            break

        # 2. ➕ Add the new user message to the history
        chat_history.append(HumanMessage(content=user_input))

        
        print("\nAssistant:  ", end="")
        
        # This will store the final *full* state of the agent's run
        last_chunk = {} 

        # 3. 🧠 Pass the FULL chat_history to the agent
        for chunk in agent_executor.stream(
            {"messages": chat_history} # 👈 PASS THE FULL HISTORY HERE
        ):
            if "agent" in chunk and "messages" in chunk["agent"]:
                for message in chunk["agent"]["messages"]:
                    print(message.content, end="")
            
            # Keep track of the last chunk to get the final response message
            last_chunk = chunk 
            
        print()
        
        # 4. 📝 Extract and add the agent's final response to the history
        # The agent's final response will be the *last* message in the `messages` list
        # of the final state (last_chunk).
        if "messages" in last_chunk and last_chunk["messages"]:
            # LangGraph/LangChain typically wraps the final output in an AIMessage
            final_message = last_chunk["messages"][-1]
            chat_history.append(final_message) 

# ... rest of your code ...
        print()

if __name__ == "__main__":
    main()