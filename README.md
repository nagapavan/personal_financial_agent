## Personal Finance AI Agent (LangChain)

### 1. Objective
Build an AI-powered Personal Finance Assistant using LangChain Agents and Tools.
The agent should help users perform financial calculations and planning such as EMI calculation,investment returns, and budget allocation. The LLM must decide which tool to use depending on the user query.
### 2. Learning Outcomes
By completing this assignment, you will learn:
• How to build AI agents using LangChain
• How to create and integrate custom tools
• How an LLM selects tools based on user queries
• Designing practical AI assistants for real-world tasks
### 3. Project Description
You will build a Personal Finance AI Agent capable of answering queries like:

• If I invest ₹5000 per month for 10 years at 12% return, how much money will I have?
• Calculate EMI for a ₹10 lakh loan at 9% interest for 20 years.
• How much should I save monthly to reach ₹20 lakh in 10 years?
• Create a monthly budget for someone earning ₹80,000.

The system should use tools to perform calculations instead of relying only on the LLM.
### 4. Required Tools
Students must implement following tools:

1. Calculator Tool
Used for general mathematical calculations.

2. EMI Calculator Tool
Used to calculate loan EMI.

EMI Formula:
EMI = P × r × (1+r)^n / ((1+r)^n - 1)

Where:
P = Loan Amount
r = Monthly Interest Rate
n = Number of Months

3. SIP Investment Calculator
Calculates future value of monthly investments.

Future Value Formula:
FV = P × ((1+r)^n − 1) / r

Where:
P = Monthly Investment
r = Monthly Return
n = Total Months

4. Budget Planner Tool
Suggest budget allocation using the 50-30-20 rule:
• 50% Needs
• 30% Wants
• 20% Savings
5. Technical Requirements
You must:
• Use LangChain
• Use an LLM (OpenAI / GPT-4o-mini)
• Create at least 3 tools
• Build an Agent that automatically selects tools
• Demonstrate the system using multiple queries
### 6. Example Queries for Testing
Students must demonstrate at least FIVE queries and Streamlit deployment

#### Examples:
1. Calculate EMI for ₹10 lakh loan at 8% interest for 20 years
2. If I invest ₹7000 monthly for 15 years at 10% return
3. Create a budget plan for income ₹90,000
4. What is 20% of ₹85,000
5. How much will I get if I invest ₹3000 per month for 5 years at 8% return



## How to run this project??

1. Copy the `.env_template` to `.env` and fill in the required env variable values
2. Setup pre-requisites:
```bash
# pip install virtualenv
# python -m venv .venv
# or
# uv venv venv

source .venv/bin/activate

# Upgrade pip
pip install -U pip
# Install dependencies
pip install -r requirements.txt
```

3. Run streamlit app from the terminal `streamlit run app.py`
4. From the app screen, you can select the required LLM configurations and start using the chatbot.