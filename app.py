# Install Python packages
!pip install -q -U playwright nest-asyncio

# Install Linux dependencies
!playwright install-deps

# Install Chromium
!python -m playwright install chromium

# Fix asyncio for notebooks
import nest_asyncio
nest_asyncio.apply()

# Install required package
!pip install -q -U langchain-google-genai

# Standard library
import os
import asyncio
from typing import Any, Dict, List, Literal, Optional

# Google Colab
from google.colab import userdata

# Pydantic
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# LangChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# LangGraph
from langgraph.graph import StateGraph, END

# Playwright
from playwright.async_api import async_playwright


class AgentAction(BaseModel):
    # The agent must pick one of these atomic actions
    action_type: Literal["click", "type", "wait", "done"] = Field(
        description="The next physical action to take on the browser page."
    )
    # The unique backendDOMNodeId calculated by the Observer node
    element_id: Optional[int] = Field(
        default=None,
        description="The backendDOMNodeId of the element to interact with. Required for 'click' and 'type'."
    )
    # The string value to enter if typing
    text_value: Optional[str] = Field(
        default=None,
        description="The text to type into a textbox. Required only if action_type is 'type'."
    )
    # The internal reasoning step
    thought: str = Field(
        description="Your internal step-by-step reasoning explaining why you are choosing this action."
    )



class AgentState(TypedDict):
    user_goal: str
    current_url: str
    cdp_client: Any              # <-- THE MISSING KEY: Allows the graph to hold the live browser session
    axtree_elements: List[Dict]
    action_history: List[str]
    next_step: Any

async def observer_node(state: AgentState) -> dict:
    print("\n--- Observing Page State ---")

    # Grab the active CDP client from our LangGraph state
    client = state["cdp_client"]

    # Request the raw tree from the Chrome engine
    raw_tree = await client.send("Accessibility.getFullAXTree")

    # Filter for actionable elements
    clean_elements = []
    for node in raw_tree.get("nodes", []):
        if node.get("ignored"):
            continue

        role = node.get("role", {}).get("value", "")
        name = node.get("name", {}).get("value", "")

        actionable_roles = ["button", "link", "textbox", "searchbox", "checkbox", "combobox"]

        if role in actionable_roles:
            node_id = node.get("backendDOMNodeId")
            clean_elements.append({
                "id": node_id,
                "role": role,
                "name": name,
                "description": f"[{node_id}] {role.capitalize()}: '{name}'"
            })

    print(f"Extracted {len(clean_elements)} actionable elements.")

    # Return the updated state payload for the Planner node to consume
    return {"axtree_elements": clean_elements}

# Ensure the Gemini environment variable is set
os.environ["GOOGLE_API_KEY"] = userdata.get('GEMINI_API_KEY')

def planner_node(state: AgentState) -> Dict[str, Any]:
    # 1. Initialize the free Gemini model with structured output enforcement
    # 'gemini-1.5-flash' is free, incredibly fast, and handles structured JSON perfectly
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.0,
        max_retries=10
    ).with_structured_output(AgentAction)

    # 2. Format page elements and historical actions
    formatted_elements = "\n".join([el["description"] for el in state["axtree_elements"]])
    formatted_history = "\n".join(state["action_history"]) if state["action_history"] else "No actions taken yet."

    # 3. Construct the prompt
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an autonomous web-browsing agent. Your objective is to achieve the user's goal by navigating "
            "the web browser using a text-based representation of the page's Accessibility Tree.\n\n"
            "Rules of Operation:\n"
            "1. Examine the Actionable Elements list below. Each element starts with its [ID].\n"
            "2. Base your choices strictly on what is available on screen.\n"
            "3. If you have fulfilled the user request, set action_type to 'done'.\n"
            "4. If the page is loading, use the 'wait' action."
        )),
        ("user", (
            "### Ultimate User Goal ###\n{user_goal}\n\n"
            "### Current URL ###\n{current_url}\n\n"
            "### Actions Previously Taken ###\n{action_history}\n\n"
            "### Active Actionable Elements on Page ###\n{elements}\n\n"
            "Analyze the state and determine your exact next action."
        ))
    ])

    # 4. Invoke the chain
    chain = prompt_template | llm

    response: AgentAction = chain.invoke({
        "user_goal": state["user_goal"],
        "current_url": state["current_url"],
        "action_history": formatted_history,
        "elements": formatted_elements
    })

    print(f"\n[Planner Thought]: {response.thought}")
    print(f"[Selected Action]: {response.action_type.upper()} on ID: {response.element_id}")

    return {"next_step": response}

async def executor_node(state: AgentState) -> Dict[str, Any]:
    action = state["next_step"]
    client = state["cdp_client"] 
    
    print(f"\n--- Executing Action ---")
    print(f"Intent: {action.action_type.upper()}")
    
    if action.action_type == "done":
        return {"action_history": state["action_history"] + ["Task completed successfully."]}

    try:
        if action.action_type in ["click", "type"]:
            obj = await client.send("DOM.resolveNode", {"backendNodeId": action.element_id})
            object_id = obj["object"]["objectId"]
            
            await client.send("DOM.scrollIntoViewIfNeeded", {"objectId": object_id})
            
            if action.action_type == "click":
                box = await client.send("DOM.getBoxModel", {"objectId": object_id})
                quads = box["model"]["content"]
                
                x = (quads[0] + quads[2]) / 2
                y = (quads[1] + quads[5]) / 2
                
                await client.send("Input.dispatchMouseEvent", {
                    "type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1
                })
                await client.send("Input.dispatchMouseEvent", {
                    "type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1
                })
                
                history_log = f"Successfully clicked element {action.element_id}."
                
            elif action.action_type == "type":
                await client.send("DOM.focus", {"objectId": object_id})
                
                # Clear existing text just in case
                await client.send("Input.dispatchKeyEvent", {"type": "rawKeyDown", "windowsVirtualKeyCode": 8}) # Backspace
                
                for char in action.text_value:
                    await client.send("Input.dispatchKeyEvent", {"type": "char", "text": char})
                
                # FIX: We removed the hardcoded Enter key (keyCode 13) submission here.
                # The agent will now rely on clicking the submit button explicitly.
                
                history_log = f"Successfully typed '{action.text_value}' into element {action.element_id}."
                
        elif action.action_type == "wait":
            history_log = "Executed intentional user wait step."
            
        # CRITICAL ADAPTATION: Allow the browser frame 1.5 seconds to physically settle
        # and render changes before looping back to the Observer node.
        await asyncio.sleep(1.5)
            
    except Exception as e:
        history_log = f"Failed to execute {action.action_type} on {action.element_id}. Error: {str(e)}"
        print(history_log)
        await asyncio.sleep(1.5)

    return {"action_history": state["action_history"] + [history_log]}

# 1. The Routing Function
# This function checks the LLM's output in the state to determine where the graph goes next.
def router(state: AgentState) -> Literal["executor", "end"]:
    next_step = state.get("next_step")

    # If the LLM outputted {"action_type": "done"}, break the loop
    if next_step and next_step.action_type == "done":
        return "end"

    # Otherwise, proceed to physical execution
    return "executor"

# 2. Initialize the Graph with our strict State schema
workflow = StateGraph(AgentState)

# 3. Add the functional nodes we built in Phases 1 & 2
workflow.add_node("observer", observer_node)  # Extracts AXTree
workflow.add_node("planner", planner_node)    # Calls GPT-4o
workflow.add_node("executor", executor_node)  # Dispatches CDP commands

# 4. Define the Data Flow (The Edges)
workflow.set_entry_point("observer")

# After observing, always plan the next move
workflow.add_edge("observer", "planner")

# After planning, use the router to decide: execute the action or end the task
workflow.add_conditional_edges(
    "planner",
    router,
    {
        "executor": "executor",
        "end": END
    }
)

# After executing an action, ALWAYS loop back to the observer to see the new page state
workflow.add_edge("executor", "observer")

# 5. Compile the final agent application
agent_app = workflow.compile()

async def run_autonomous_agent(user_prompt: str, starting_url: str):
    print(f"Initializing Agent Task: {user_prompt}")

    async with async_playwright() as p:
        # 1. Spin up the headless cloud browser
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context()
        page = await context.new_page()

        # 2. Navigate to the starting location
        await page.goto(starting_url)

        # 3. Open the CDP Session that all nodes will share
        cdp_client = await page.context.new_cdp_session(page)

        # 4. Define the initial state payload
        initial_state = {
            "user_goal": user_prompt,
            "current_url": starting_url,
            "cdp_client": cdp_client, # Passed so the Executor and Observer can control the browser
            "axtree_elements": [],
            "action_history": [],
            "next_step": None
        }

        # 5. Run the Graph Loop
        # We use a recursion limit to prevent the agent from looping infinitely if it gets confused
        config = {"recursion_limit": 25}

        print("\n--- Starting Cognitive Loop ---")
        try:
            # invoke() will run the graph until it hits the END node or the recursion limit
            final_state = await agent_app.ainvoke(initial_state, config)
            print("\n--- Task Terminated Successfully ---")

        except Exception as e:
            print(f"\n--- Agent Crashed --- \nError: {e}")

        finally:
            # Always clean up the cloud browser resources
            await browser.close()

# Execute the final agent
task = "Search for 'LangGraph documentation' and find the title of the first result."
start_url = "https://html.duckduckgo.com/html/"

# Using top-level await for Colab
await run_autonomous_agent(task, start_url)
