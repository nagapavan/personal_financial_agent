import json
import os
from typing import TypedDict, List, Dict, Any, Optional

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import StateGraph, START, END

# Import model provider classes
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain.agents import create_agent

from simpleeval import simple_eval
from dotenv import load_dotenv


# ==========================================
# Configuration & Constants
# ==========================================
MODEL_SOURCE_MAP = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "ollama": "OLLAMA_API_KEY",
    "lmstudio": "LMSTUDIO_API_KEY"
}

MODEL_NAMES_MAP = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-flash-latest",
    "ollama": "qwen3:8b",
    "lmstudio": "google/gemma-4-12b-qat"
}

LOCAL_MODEL_RUNNERS_MAP = {
    "ollama": "http://localhost:11434",
    "lmstudio": "http://localhost:1234/v1" 
}


# ==========================================
# Utility Functions
# ==========================================
def get_llm_model(model_source: str, api_key: Optional[str] = None, base_url: Optional[str] = None) -> Optional[BaseChatModel]:
    """Instantiates and returns the appropriate LLM based on the source provider."""
    if api_key is None or api_key == "":
        env_var_name = MODEL_SOURCE_MAP.get(model_source)
        if env_var_name:
            api_key = os.getenv(env_var_name)
    
    # Cloud Models
    if model_source in ["openai", "gemini"]:
        if not api_key:
            print(f"API key missing for {model_source}. Please provide it in the UI or .env file.")
            return None
            
        if model_source == "openai":
            return ChatOpenAI(model=MODEL_NAMES_MAP[model_source], api_key=api_key)
        elif model_source == "gemini":
            return ChatGoogleGenerativeAI(model=MODEL_NAMES_MAP[model_source], google_api_key=api_key)
            
    # Local Models
    elif model_source == "ollama":
        url = base_url or LOCAL_MODEL_RUNNERS_MAP[model_source]
        return ChatOllama(
            model=MODEL_NAMES_MAP[model_source], 
            base_url=url
        )
    elif model_source == "lmstudio":
        url = base_url or LOCAL_MODEL_RUNNERS_MAP[model_source]
        return ChatOpenAI(
            model=MODEL_NAMES_MAP[model_source], 
            base_url=url, 
            api_key="lm-studio"
        )
        
    print("Unknown model source")
    return None


def format_currency(amount, currency_symbol=None) -> str:
    """Formats a number as currency string."""
    try:
        val = float(amount)
        if currency_symbol is None:
            return f"{val:,.2f}"
        else:
            return f"{currency_symbol}{val:,.2f}"
    except (ValueError, TypeError):
        return str(amount)

# ==========================================
# Required Agent Tools (Placeholders)
# ==========================================

@tool
def calculator_tool(expression: str) -> str:
    """Used for general mathematical calculations.
    
    Args:
        expression: A mathematical expression string (e.g., '85000 * 0.20').
    """
    # going with a package tool instead of full implementation for the convenience
    error = False
    try:
        result = simple_eval(expression)
    except Exception as e:
        result = getattr(e, 'message', str(e))
        error = True
    
    return {
        "answer": format_currency(result),
        "error": error,
        "question": expression,
    }
    



@tool
def emi_calculator_tool(principal: float, annual_rate: float, tenure_years: float) -> str:
    """Calculates Equated Monthly Installment (EMI) for a loan.
    Formula: EMI = P * r * (1+r)^n / ((1+r)^n - 1)
    
    Args:
        principal: Loan principal amount P (e.g., 1000000)
        annual_rate: Annual interest rate in percent (e.g., 9.0)
        tenure_years: Loan tenure in years (e.g., 20)
    """
    r = (annual_rate / 100.0) / 12.0
    n = tenure_years * 12.0
    emi_formula = f"({principal} * {r} * (1 + {r}) ** {n}) / ((1 + {r}) ** {n} - 1)"
    value = calculator_tool.run(emi_formula)
    if isinstance(value, dict) and value.get("error"):
        return {
            "answer": "I am sorry, I cannot calculate EMI for the given values. Please try again.",
            "formula": emi_formula,
            "principal": principal,
            "annual_rate": annual_rate,
            "tenure_years": tenure_years
        }
    else:
        ans = value.get("answer") if isinstance(value, dict) else format_currency(value)
        return {
            "answer": ans,
            "formula": emi_formula,
            "principal": principal,
            "annual_rate": annual_rate,
            "tenure_years": tenure_years
        }


@tool
def sip_calculator_tool(monthly_investment: float, annual_return_rate: float, tenure_years: float) -> str:
    """Calculates future value (FV) of monthly Systematic Investment Plan (SIP).
    Formula: FV = P * ((1+r)^n - 1) / r
    
    Args:
        monthly_investment: Monthly investment amount P (e.g., 5000)
        annual_return_rate: Expected annual return rate in percent (e.g., 12.0)
        tenure_years: Investment duration in years (e.g., 10)
    """
    r = (annual_return_rate / 100.0) / 12.0
    n = tenure_years * 12.0
    sip_formula = f"({monthly_investment} * ((1 + {r}) ** {n} - 1)) / {r}"
    value = calculator_tool.run(sip_formula)
    if isinstance(value, dict) and value.get("error"):
        return {
            "answer": "I am sorry, I cannot calculate SIP for the given values. Please try again.",
            "formula": sip_formula,
            "monthly_investment": monthly_investment,
            "annual_return_rate": annual_return_rate,
            "tenure_years": tenure_years
        }
    else:   
        ans = value.get("answer") if isinstance(value, dict) else format_currency(value)
        return {
            "answer": ans,
            "formula": sip_formula,
            "monthly_investment": monthly_investment,
            "annual_return_rate": annual_return_rate,
            "tenure_years": tenure_years
        }


@tool
def budget_planner_tool(monthly_income: float) -> str:
    """Suggests budget allocation using the 50-30-20 rule:
    - 50% Needs
    - 30% Wants
    - 20% Savings
    
    Args:
        monthly_income: Total monthly income (e.g., 80000)
    """
    needs = monthly_income * 0.50
    wants = monthly_income * 0.30
    savings = monthly_income * 0.20
    return {
        "answer": {
            "needs": format_currency(needs),
            "wants": format_currency(wants),
            "savings": format_currency(savings)
        },
        "formula": "Needs = 50% of monthly income, Wants = 30% of monthly income, Savings = 20% of monthly income",
        "monthly_income": monthly_income
    }


# ==========================================
# Graph State Definition
# ==========================================
class FinanceAgentState(TypedDict):
    """Represents the state of the Personal Finance Agent workflow."""
    question: str
    intent: str
    response: str
    
    # Optional LLM context parameters
    model_source: str
    model_key: str
    base_url: str


# ==========================================
# Agent Nodes (Placeholders)
# ==========================================

def intent_detector_node(state: FinanceAgentState) -> FinanceAgentState:
    """Analyzes the user's financial question to detect the intent / required tool."""
    llm = get_llm_model(state["model_source"], state["model_key"], state["base_url"])
    if not llm:
        query = state["question"].lower()
        if "emi" in query:
            state["intent"] = "emi"
        elif "sip" in query or "invest" in query:
            state["intent"] = "sip"
        elif "budget" in query:
            state["intent"] = "budget"
        elif "calc" in query or "math" in query:
            state["intent"] = "calculator"
        else:
            state["intent"] = "general"
    else:
        # Build prompt for intent detection
        prompt = f"Classify the financial query into exactly ONE word [emi, sip, budget, calculator, general]: '{state['question']}'"
        intent = llm.invoke(prompt).content.strip().lower()
        state["intent"] = intent
    
    return state

def extract_values_from_user_question(question: str) -> dict:
    """Extracts values from user question."""
    # The idea is to evaluate the user query with NLP and extract the values from the user question.
    # We can use regex to extract the values from the user question. Or 
    # we can use the LLM to extract the values from the user question - we can use a local model or low-cost cloud model here.
    # For this assignment, skipping this step by adding respective tools to the llm agent itself.
    pass
    

PLAIN_TEXT_FORMAT_PROMPT = "Present all formulas and mathematical steps in clean plain-text string format (e.g., EMI = (P * r * (1 + r)^n) / ((1 + r)^n - 1)). Do NOT use LaTeX tags like \\frac, \\left, \\right, or \\[ \\]."


def emi_agent_node(state: FinanceAgentState) -> FinanceAgentState:
    """Handles loan EMI calculation queries."""
    question = state["question"]
    llm = get_llm_model(state["model_source"], state.get("model_key"), state.get("base_url"))

    # Ideal case, we do not require the agent here, we can directly use the tool.run() function
    # res = emi_calculator_tool.run(question)
    # Keeping the agent here for learning purposes. Production level code, we would not use the agent here.
    # We can add more tools to the emi agent, for example, if the user asks for a complex EMI calculation,
    # we can use multiple tools to calculate the result.
    
    # Create agent with tool matching class pattern
    agent = create_agent(
        model=llm,
        tools=[emi_calculator_tool],
        system_prompt=f"Calculate EMI for the loan details provided by the user. {PLAIN_TEXT_FORMAT_PROMPT}"
    )
    
    result = agent.invoke({"messages": [("user", question)]})
    return {"response": result["messages"][-1].content}


def sip_agent_node(state: FinanceAgentState) -> FinanceAgentState:
    """Handles SIP / investment return queries."""
    question = state["question"]
    llm = get_llm_model(state["model_source"], state.get("model_key"), state.get("base_url"))
    
    # Ideal case, we do not require the agent here, we can directly use the tool.run() function
    # res = sip_calculator_tool.run(question)
    # Keeping the agent here for learning purposes. Production level code, we would not use the agent here.
    # We can add more tools to the sip agent, for example, if the user asks for a complex SIP calculation,
    # we can use multiple tools to calculate the result.
    # Similarly for the other agents

    # Create agent with tool matching class pattern
    agent = create_agent(
        model=llm,
        tools=[sip_calculator_tool],
        system_prompt=f"Calculate SIP for the investment details provided by the user. {PLAIN_TEXT_FORMAT_PROMPT}"
    )
    
    result = agent.invoke({"messages": [("user", question)]})
    return {"response": result["messages"][-1].content}


def budget_agent_node(state: FinanceAgentState) -> FinanceAgentState:
    """Handles monthly budget allocation queries."""
    question = state["question"]
    llm = get_llm_model(state["model_source"], state.get("model_key"), state.get("base_url"))
    # Ideal case, we do not require the agent here, we can directly use the tool.run() function
    # res = budget_planner_tool.run(question)
    # Keeping the agent here for learning purposes. Production level code, we would not use the agent here.
    # We can add more tools to the budget agent, for example, if the user asks for a complex budget plan,
    # we can use multiple tools to calculate the result.
    
    
    # Create agent with tool matching class pattern
    agent = create_agent(
        model=llm,
        tools=[budget_planner_tool],
        system_prompt=f"Calculate budget allocation using the 50-30-20 rule. {PLAIN_TEXT_FORMAT_PROMPT}"
    )
    
    result = agent.invoke({"messages": [("user", question)]})
    return {"response": result["messages"][-1].content}


def calculator_agent_node(state: FinanceAgentState) -> FinanceAgentState:
    """Handles general math calculation queries."""
    question = state["question"]
    llm = get_llm_model(state["model_source"], state.get("model_key"), state.get("base_url"))
    
    # Ideal case, we do not require the agent here, we can directly use the tool.run() function
    # res = calculator_tool.run(question)
    # Keeping the agent here for learning purposes. Production level code, we would not use the agent here.
    # We can add more tools to the calculator agent, for example, if the user asks for a complex calculation, 
    # we can use multiple tools to calculate the result.

    
    # Create agent with tool matching class pattern
    agent = create_agent(
        model=llm,
        tools=[calculator_tool],
        system_prompt=f"Calculate the mathematical expression for the user query. {PLAIN_TEXT_FORMAT_PROMPT}"
    )
    
    result = agent.invoke({"messages": [("user", question)]})
    return {"response": result["messages"][-1].content}


def general_assistant_node(state: FinanceAgentState) -> FinanceAgentState:
    """Handles general financial Q&A that does not require specific tools."""
    question = state["question"]
    llm = get_llm_model(state["model_source"], state.get("model_key"), state.get("base_url"))
    
    # Create agent with tool matching class pattern
    agent = create_agent(
        model=llm,
        tools=[budget_planner_tool],
        system_prompt=f"Provide financial assistance. {PLAIN_TEXT_FORMAT_PROMPT}"
    )
    
    result = agent.invoke({"messages": [("user", question)]})
    return {"response": result["messages"][-1].content}


# ==========================================
# Router (Conditional Edges)
# ==========================================

def route_finance_query(state: FinanceAgentState) -> str:
    """Routes the execution path based on the detected query intent."""
    intent = state.get("intent", "").lower()
    
    if "emi" in intent:
        return "emi_node"
    elif "sip" in intent or "invest" in intent:
        return "sip_node"
    elif "budget" in intent:
        return "budget_node"
    elif "calc" in intent or "math" in intent:
        return "calculator_node"
    else:
        return "general_node"


# ==========================================
# Graph Compilation
# ==========================================

def build_finance_agent_graph():
    """Builds and compiles the LangGraph StateGraph workflow for Personal Finance AI Agent."""
    workflow = StateGraph(FinanceAgentState)
    
    # Add nodes
    workflow.add_node("intent_node", intent_detector_node)
    workflow.add_node("emi_node", emi_agent_node)
    workflow.add_node("sip_node", sip_agent_node)
    workflow.add_node("budget_node", budget_agent_node)
    workflow.add_node("calculator_node", calculator_agent_node)
    workflow.add_node("general_node", general_assistant_node)
    
    # Define entry edge
    workflow.add_edge(START, "intent_node")
    
    # Define conditional routing from intent_node
    workflow.add_conditional_edges(
        "intent_node",
        route_finance_query,
        {
            "emi_node": "emi_node",
            "sip_node": "sip_node",
            "budget_node": "budget_node",
            "calculator_node": "calculator_node",
            "general_node": "general_node"
        }
    )
    
    # Connect terminal nodes to END
    workflow.add_edge("emi_node", END)
    workflow.add_edge("sip_node", END)
    workflow.add_edge("budget_node", END)
    workflow.add_edge("calculator_node", END)
    workflow.add_edge("general_node", END)
    
    return workflow.compile()

# # alternative version with a single agent (not using graph)
# # Universal Personal Finance Agent
# universal_personal_finance_agent = create_agent(
#     model=llm,
#     tools=all_tools,
#     system_prompt="""You are a Personal Finance AI Assistant.
#     Analyze the user query and select the appropriate tool (EMI, SIP, Budget Planner, or Calculator) 
#     to answer financial questions accurately."""
# )


finance_graph = build_finance_agent_graph()


def process_financial_query(question: str, model_source: str = "openai", model_key: Optional[str] = None, base_url: Optional[str] = None) -> dict:
    """Wrapper function to invoke the finance agent graph from Streamlit or notebooks."""
    initial_state = {
        "question": question,
        "intent": "",
        "response": "",
        "model_source": model_source,
        "model_key": model_key or "",
        "base_url": base_url or ""
    }
    
    return finance_graph.invoke(initial_state)


if __name__ == "__main__":
    load_dotenv()
    print(process_financial_query("How much money will I have if I invest ₹5000 per month for 10 years at 12% return?"))
    print(process_financial_query("Calculate EMI for a ₹10 lakh loan at 9% interest for 20 years"))
    print(process_financial_query("How much should I save monthly to reach ₹20 lakh in 10 years?"))
    print(process_financial_query("Create a monthly budget for someone earning ₹80,000"))
    print(process_financial_query("What would be the better tenure if my monthly income is 3,00,000 - with fixed expenses of 1,50,000 and savings of 50,000 INR"))
    print(process_financial_query("Help me calculate EMI for a 1 Cr INR loan for 10 years with 8.5% rate of interest"))
    print(process_financial_query("What is 20% of ₹85,000"))