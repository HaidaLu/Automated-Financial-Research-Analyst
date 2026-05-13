import json

from services.llm import get_llm_service
from typing_extensions import TypedDict
from typing import  Any, Dict, List, Optional, TypedDict, Annotated
from tools.pdf_parser import PDFParserTool

# TODO: define a more comprehensive state for agent. Create Node classes. 
class AgentState(TypedDict):
    query: str
    messages: list[Dict[str, str]]
    final_answer: str
    error: Optional[str]

    # Add more fields as needed
    # Router 
    intent: str
    reasoning_steps: List[str]

    # Planner
    current_step: int
    plan: List[Dict[str, Any]]

    # Executor
    tool_results: List[Dict[str, Any]]
    should_continue: bool

    # Reflector
    reflections: List[Dict[str, Any]]
    iteration: int
    max_iterations: int

class RouterNode:
    def __init__(self):
        self.llm = get_llm_service()
    
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = state['query']
        prompt = f"""You are a financial research assistant router. Your task is to analyze the user's query and determine which specialized agent is best suited to answer it. 
        User's query: {query}

        Optional Intentions:
        1. data_query - for queries that require retrieving specific financial data or metrics.
        2. analysis - deep analysis of financial reports, market trends, or company performance. May need code execution and data visualization.
        3. research - for queries that require gathering information from various sources or latest news.
        4. general - for general financial questions that do not need data retrieval.
        
        Please analyze the user's query's intention and return json format:
        {{
            "intention": "data_query/analysis/research/general",
            "reason": "your reasoning for choosing this intention"
            "suggested_tools": ["list of tools that the agent can use to answer the query, e.g. database, code_execution, web_search, etc."]
        }}
        only return the json, do not include any other text.
"""
        response = self.llm.simple_chat(prompt)

        try:
            result = json.loads(response.strip())
            intent = result.get("intention", "general")
            reason = result.get("reason", "")
            suggested_tools = result.get("suggested_tools", [])
        except json.JSONDecodeError:
            intent = "general"
            reason = "Failed to parse LLM response, defaulting to general."
            suggested_tools = []
        return {
            "intent": intent,
            "reasoning_steps": state.get("reasoning_steps", []) + [
                f"[Router] identified intention: {intent}, reason: {reason}"
            ]
        }

class PlannerNode:
    def __init__(self):
        self.llm = get_llm_service()
    
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = state['query']
        intent = state['intent']

        if intent == "analysis":
            return self._plan_with_code(query, state)

        reasoning_steps = state.get('reasoning_steps', [])
        prompt = f"""You are a financial research assistant planner. Based on the identified intention: {intent}, and the reasoning steps so far: {reasoning_steps}, please create a detailed plan for how to answer the user's query: {query}. 
    
        Tools you can use:
        1. text2sql - for generating SQL queries to retrieve data from the database.
        2. code_executor - for executing Python code to perform data analysis or visualization.
        3. pdf_parser - for extracting information from financial reports in PDF format.
        4. web_search - for searching the web for latest news or information.
        5. rag_search - for retrieving relevant documents from the knowledge base using retrieval-augmented generation.

        Please return the plan in json format:
        {{
            "plan": [
                {{"step": 1, "action": "action description, e.g. use text2sql to query the database for revenue data", "tool": "name of the tool", "params": {{"param"}}}},
                ...
            ],
            "reasoning": "your reasoning for creating this plan"
        }}
        only return the json, do not include any other text.
"""
        response = self.llm.simple_chat(prompt)

        try:
            result = json.loads(response.strip())
            plan = result.get("plan", [])
            reasoning = result.get("reasoning", "")
            
        except json.JSONDecodeError:
            if intent == "data_query":
                plan = [{"step": 1, "action": "use text2sql to query the database for relevant data", "tool": "text2sql", "params": {"question": query}}]
            else:
                plan = [{"step": 1, "action": "answer directly", "tool": None, "params": {}}]
        return {
            "plan": plan,
            "current_step": 0,
            "reasoning_steps": state.get("reasoning_steps", []) + [
                f"[Planner] created plan with {len(plan)} steps: {reasoning}"
            ]
        }
        
    def _plan_with_code(self, query: str, state: AgentState) -> Dict[str, Any]:
        # For analysis intent, we want to create a plan that involves code execution for data analysis and visualization.
        prompt = f"""You are a financial research assistant planner specialized in creating plans that involve code execution for data analysis. The user's query is: {query}.

User query: {query}

available data tables:
1. stocks - stock information (stock_code, stock_name, industry, sector, market_cap, pe_ratio, pb_ratio, listing_date)
2. financials - financial data (stock_code, report_date, report_type, revenue, net_profit, roe, roa, total_assets, gross_margin, net_margin)
3. market_data - market data (stock_code, trade_date, open_price, close_price, high_price, low_price, volume, amount, change_pct, turnover_rate)
4. research_reports - research reports (stock_code, title, analyst, institution, rating, target_price, publish_date, summary)

Note: pe_ratio and pb_ratio are in the stocks table, not in the financials table.

Please generate analysis plan, return JSON format:
{{
    "data_query": "the data description (for text2sql), must explicitly specify which fields to return",
    "expected_fields": ["list of fields that will be returned by the query"],
    "analysis_code": "Python analysis code (using pandas to process the data variable, matplotlib for plotting, charts saved to output/charts/ directory)",
    "reasoning": "analysis reasoning for the chosen data query and analysis code"
}}

Important rules:
1. data_query must explicitly specify all fields to be queried, and filtering should be done at the SQL level (e.g., WHERE industry = 'bank')
2. expected_fields lists the actual fields that will be returned by the query
3. analysis_code can only use fields listed in expected_fields, absolutely no other fields

Analysis code requirements:
1. Assume data has been retrieved via text2sql and stored in the variable data (a list of dictionaries)
2. Use pd.DataFrame(data) to convert the data to a DataFrame
3. Use pandas to process the data and print key analysis results
4. If charting is needed, use matplotlib (plt.figure, plt.bar, plt.plot, etc.)
5. Important: Do not call plt.savefig(), the system will automatically capture the charts
6. Only use the fields listed in expected_fields, do not assume other fields exist
7. Available variables: pd, np, plt, datetime, data

For example, if the user asks "The top 5 bank stocks by market cap", the plan should be:
- data_query: "Query stocks in the 'Bank' industry, return stock_code, stock_name, market_cap, ordered by market_cap descending, take top 5"
- expected_fields: ["stock_code", "stock_name", "market_cap"]
- analysis_code: only use stock_code, stock_name, market_cap these 3 fields to create a bar chart of the top 5 bank stocks by market cap.

Only return JSON, do not include any other text."""

        response = self.llm.simple_chat(prompt)

        try:
            result = json.loads(response.strip())
            data_query = result.get("data_query", query)
            analysis_code = result.get("analysis_code", "print('No analysis code provided')")
            reasoning = result.get("reasoning", "")
        except json.JSONDecodeError:
            data_query = query
            analysis_code = """
import pandas as pd
df = pd.DataFrame(data)
print("Data preview:")
print(df.describe())
print("\\nFirst 5 rows:")
print(df.head())
"""
            reasoning = "Using default analysis plan"

        plan = [
            {
                "step": 1,
                "action": f"Query data: {data_query[:50]}...",
                "tool": "text2sql",
                "params": {"question": data_query}
            },
            {
                "step": 2,
                "action": "Execute analysis code",
                "tool": "code_executor",
                "params": {"code": analysis_code, "use_previous_data": True}
            }
        ]

        return {
            "plan": plan,
            "current_step": 0,
            "reasoning_steps": state.get("reasoning_steps", []) + [
                f"[Planning] Analysis task, generated 2-step plan: {reasoning}"
            ]
        }
    
class ExecutorNode:
    def __init__(self):
        self.llm = get_llm_service()
        # TODO: add more tools
        self.tools = {
                "text2sql":Text2SQLTool(),
                "code_executor": CodeExecutorTool(),
                "pdf_parser": PDFParserTool(),
                "web_search": WebSearchTool(),
                "rag_search": RAGSearchTool(),
        }
    
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        # This node will execute the current step in the plan. Implementation will depend on the tools available.
        plan = state.get("plan", [])
        current_step = state.get("current_step", 0)
        tool_results = state.get("tool_results", [])
        reasoning_steps = state.get("reasoning_steps", [])

        if current_step >= len(plan):
            return {
                "should_continue": False,
                "reasoning_steps": reasoning_steps + ["[Executor] Plan completed."]
            }
        
        step = plan[current_step]
        tool_name = step.get("tool")
        params = step.get("params", {})
        action = step.get("action", "")

        reasoning_steps.append(f"[Executor] Step {current_step+1}: {action}")

        if tool_name and tool_name in self.tools:
            tool = self.tools[tool_name]
            if tool_name == "text2sql":
                question = params.get("question", state["query"])
                result = tool.run(question)
            elif tool_name == "code_executor":
                code = params.get("code", "")
                data = params.get("data")

                
                if params.get("use_previous_data") and tool_results:
                    # search for the most recent text2sql result in tool_results to get the data
                    for prev_result in reversed(tool_results):
                        if prev_result.get("tool") == "text2sql":
                            prev_data = prev_result.get("result", {})
                            # text2sql result is expected to have a "data" field which is a list of dictionaries
                            raw_data = prev_data.get("raw_data") or prev_data.get("data")
                            if prev_data.get("success") and raw_data:
                                data = raw_data
                                reasoning_steps.append(f"[Executor] Found previous text2sql data with {len(data)} records for code execution.")
                            else:
                                # text2sql failed or returned no data, we should not execute the code as it may cause errors. We can either skip this step or execute with empty data. Here we choose to execute with empty data and let the code handle it (e.g., by printing a warning message).
                                data = []
                                error_msg = prev_data.get("error", "No results returned from text2sql.")
                                reasoning_steps.append(f"[Warning] Previous text2sql step failed or returned no data. Executing code with empty data. text2sql error: {error_msg}")
                            break

                result = tool.run(code, data)
            elif tool_name == "pdf_parser":
                file_path = params.get("file_path", "data/中金公司2025年中期报告.pdf")
                result = tool.run(file_path)
            elif tool_name == "web_search":
                query = params.get("query", state["query"])
                result = tool.run(query)
            elif tool_name == "rag_search":
                query = params.get("query", state["query"])
                result = tool.run(query)
            else:
                result = {"error": f"unknown tool: {tool_name}"}
            
            tool_results.append({
                "step": current_step + 1,
                "tool": tool_name,
                "params": params,
                "result": result
            })
            
            reasoning_steps.append(f"[Executor] Tool {tool_name} completed.")
        else:
            # 无需工具，直接用LLM回答
            response = self.llm.simple_chat(
                f"Please answer this financial question: {state['query']}",
                "You are a professional financial analyst."
            )
            tool_results.append({
                "step": current_step + 1,
                "tool": "llm",
                "result": {"answer": response}
            })
        
        return {
            "current_step": current_step + 1,
            "tool_results": tool_results,
            "reasoning_steps": reasoning_steps,
            "should_continue": current_step + 1 < len(plan)
        }

class ReflectorNode:
    def __init__(self):
        self.llm = get_llm_service()
    
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        # This node will reflect on the tool results and reasoning steps to determine if the agent should continue with the current plan or re-plan.
        query = state['query']
        tool_results = state.get("tool_results", [])
        reflections = state.get("reflections", [])
        iteration = state.get("iteration", 0)
        max_iterations = state.get("max_iterations", 3)


        results_summary = json.dumps(tool_results, ensure_ascii=False, indent=2)[:3000]
        prompt = f"""You are a financial research assistant reflector. Your task is to reflect on the tool results and reasoning steps to determine if the agent should continue with the current plan or if it needs to re-plan.

User query: {query}
current iteration: {iteration + 1} / {max_iterations}
Tool results so far: {results_summary}

please reflection on the results and answer the following questions:
1. Based on the tool results and reasoning steps, do you think the current plan is effective in answering the user's query? 
2. Does it need extra data or analysis?
3. Is there anything missing or error in the tool results that would prevent the agent from successfully answering the query?
4. Do we need to dive deeper into analysis, or we can directly answer the question based on current results?

Please answer in JSON format:
{{
    "reflection": "your reflection on the current results and plan",
    "is_complete": true/false (true means we can answer the question based on current results, false means we need to continue with the plan or re-plan)
    "missing_aspects": "if there are any missing aspects or errors in the current results, please describe them here"
    "suggested_actions": "based on the reflection, suggest next actions for the agent. If is_complete is false, suggest whether to continue with current plan or to re-plan, and what specific steps to take."
    "confidence": 0.0 - 1.0
}}
only return JSON, do not include any other text.
"""
        response = self.llm.simple_chat(prompt)

        try:
            result = json.loads(response.strip())
            reflection = result.get("reflection", "")
            is_complete = result.get("is_complete", False)
            missing_aspects = result.get("missing_aspects", "")
            suggested_actions = result.get("suggested_actions", "")
            confidence = result.get("confidence", 0.0)
        except json.JSONDecodeError:
            reflection = "Failed to parse reflection response."
            is_complete = False
            missing_aspects = "Unknown"
            suggested_actions = "Continue with current plan."
            confidence = 0.0
        reflections.append({
            "iteration": iteration + 1,
            "reflection": reflection,
            "confidence": confidence,
        })
        should_continue = (
            not is_complete and 
            iteration + 1 < max_iterations and
            confidence < 0.8 and
            len(suggested_actions) > 0
        )

        new_plan = []
        if should_continue and suggested_actions:
            new_plan = self._generate_new_plan(suggested_actions, state) 
        return {
            "reflections": reflections,
            "iteration": iteration + 1,
            "should_continue": should_continue,
            "plan": new_plan if should_continue else state.get("plan", []),
            "current_step": 0 if should_continue else state.get("current_step", 0),
            "reasoning_steps": state.get("reasoning_steps", []) + [
                f"[Reflection] Iteration {iteration + 1}: {reflection} Suggested actions: {suggested_actions}"
            ]
        }
    
    def _generate_new_plan(self, suggested_actions: str, state: AgentState) -> List[Dict]:
        new_plan = []
        for i, action in enumerate(suggested_actions[:3]):
            tool = None
            if "data" in action or "query" in action:
                tool = "text2sql"
            elif "analysis" in action or "calculation" in action:
                tool = "code_executor"
            elif "search" in action or "news" in action:
                tool = "web_search"
            elif "document" in action or "report" in action:
                tool = "rag_search"
            
            new_plan.append({
                "step": i + 1,
                "action": action,
                "tool": tool,
                "params": {"question": action} if tool == "text2sql" else {}
            })
        return new_plan

class CriticNode:
    def __init__(self):
        self.llm = get_llm_service()
    
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        # This node will act as a critic to evaluate the tool results and reasoning steps, and provide feedback for improvement.
        query = state['query']
        tool_results = state.get("tool_results", [])
        reflections = state.get("reflections", [])
        reasoning_steps = state.get("reasoning_steps", [])

        results_summary = []
        for tr in tool_results:
            result = tr.get("result", {})
            if isinstance(result, dict):
                if "answer" in result:
                    results_summary.append(f"[{tr.get('tool', 'unknown')}]: {result['answer']}")
                elif "output" in result:
                    results_summary.append(f"[{tr.get('tool', 'unknown')}]: {result['output']}")
                elif "summary" in result:
                    results_summary.append(f"[{tr.get('tool', 'unknown')}]: {result['summary']}")

        prompt = f"""You are a financial research assistant critic. Your task is to critically evaluate the tool results and reasoning steps to provide constructive feedback for improvement.

User query: {query}

collected information:
{chr(10).join(results_summary) if results_summary else "No significant results yet."}

reflections so far:
{json.dumps([r['reflection'] for r in reflections], ensure_ascii=False, indent=2) if reflections else "No reflections yet."}


Requirements for feedback:
1. Be professional and accurate in evaluating the financial research process.
2. If it involves data retrieval, evaluate the relevance and accuracy of the retrieved data.
3. If it involves table or graph, evaluate the clarity and informativeness of the visualization.
4. Provide risk assessment if applicable, e.g. if the analysis is based on limited data or assumptions.
5. Be clear and easy to understand, avoid jargon and complex language.

Please provide your feedback."""
        final_answer = self.llm.simple_chat(prompt)
        return {
            "final_answer": final_answer,
            "should_continue": False,
            "reasoning_steps": reasoning_steps + [
                "[Critic] generated final answer",
                f"[Done] analysis completed. Executed {len(tool_results)} tool steps, {len(reflections)} reflections    ..."
            ]
        }