from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

import os
import sys
from typing import Dict, Any, List, Optional, TypedDict, Annotated, Literal
from datetime import datetime

from agents.nodes import CriticNode, ExecutorNode, ReflectorNode, RouterNode, PlannerNode, AgentState

def create_finance_analyst_graph():
    router = RouterNode()
    planner = PlannerNode()
    executor = ExecutorNode()
    reflection = ReflectorNode()
    critic = CriticNode()
    workflow = StateGraph(AgentState)
    workflow.add_node("router", router)
    workflow.add_node("planner", planner)
    workflow.add_node("executor", executor)
    workflow.add_node("reflector", reflection)
    workflow.add_node("critic", critic)

    workflow.set_entry_point("router")

    workflow.add_edge("router", "planner")
    workflow.add_edge("planner", "executor")

    def should_continue_executor(state: AgentState) -> Literal["executor", "reflector"]:
        if state.get("should_continue", False):
            return "executor"
        else:
            return "reflector"
        
    workflow.add_conditional_edges(
        "executor",
        should_continue_executor, 
        {
            "executor": "executor",
            "reflector": "reflector"
        }
    )

    def should_reflect_again(state: AgentState) -> Literal["reflector", "critic"]:
        if state.get("should_continue", False) and state.get("iteration", 0) < state.get("max_iterations", 3):
            return "planner"
        else:
            return "critic"
        
    workflow.add_conditional_edges(
        "reflector",
        should_reflect_again,
        {
            "planner": "planner",
            "critic": "critic"
        }
    )

    workflow.add_edge("critic", END)

    memory = MemorySaver()
    app = workflow.compile(memory_saver=memory)

    return app 



class FinanceAnalystAgent:
    """Finance Analyst Agent wrapper class"""

    def __init__(self):
        self.graph = create_finance_analyst_graph()
        self.thread_id = 0

    def analyze(self, query: str, max_iterations: int = 3) -> Dict[str, Any]:
        """
        Execute financial analysis

        Args:
            query: User query
            max_iterations: Maximum number of iterations

        Returns:
            Analysis result
        """
        self.thread_id += 1
        
        initial_state = {
            "messages": [{"role": "user", "content": query}],
            "query": query,
            "intent": "",
            "plan": [],
            "current_step": 0,
            "tool_calls": [],
            "tool_results": [],
            "reasoning_steps": [],
            "reflections": [],
            "should_continue": True,
            "iteration": 0,
            "max_iterations": max_iterations,
            "final_answer": "",
            "error": None
        }
        
        config = {"configurable": {"thread_id": str(self.thread_id)}}
        
        try:
            result = self.graph.invoke(initial_state, config)
            
            return {
                "success": True,
                "query": query,
                "intent": result.get("intent", ""),
                "answer": result.get("final_answer", ""),
                "reasoning_steps": result.get("reasoning_steps", []),
                "reflections": result.get("reflections", []),
                "tool_results": result.get("tool_results", []),
                "iterations": result.get("iteration", 0)
            }
        except Exception as e:
            return {
                "success": False,
                "query": query,
                "error": str(e),
                "answer": f"An error occurred during analysis: {str(e)}"
            }

    def stream_analyze(self, query: str, max_iterations: int = 3):
        """
        Stream financial analysis execution

        Args:
            query: User query
            max_iterations: Maximum number of iterations

        Yields:
            State updates for each step
        """
        self.thread_id += 1
        
        initial_state = {
            "messages": [{"role": "user", "content": query}],
            "query": query,
            "intent": "",
            "plan": [],
            "current_step": 0,
            "tool_calls": [],
            "tool_results": [],
            "reasoning_steps": [],
            "reflections": [],
            "should_continue": True,
            "iteration": 0,
            "max_iterations": max_iterations,
            "final_answer": "",
            "error": None
        }
        
        config = {"configurable": {"thread_id": str(self.thread_id)}}
        
        try:
            for event in self.graph.stream(initial_state, config):
                for node_name, state in event.items():
                    yield {
                        "node": node_name,
                        "state": state,
                        "timestamp": datetime.now().isoformat()
                    }
        except Exception as e:
            yield {
                "node": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }


def analyze_query(query: str, max_iterations: int = 3) -> Dict[str, Any]:
    """
    Convenience analysis function

    Args:
        query: User query
        max_iterations: Maximum number of iterations

    Returns:
        Analysis result
    """
    agent = FinanceAnalystAgent()
    return agent.analyze(query, max_iterations)


if __name__ == "__main__":
    print("=" * 60)
    print("Automated Financial Research Analyst - Test")
    print("=" * 60)

    from database.init_db import init_database
    init_database()

    test_queries = [
        "What are the 5 bank stocks with the largest market cap?",
        # "Analyze the financial status of Kweichow Moutai",
        # "What are the latest news in the new energy sector?"
    ]

    agent = FinanceAnalystAgent()

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print("=" * 60)

        result = agent.analyze(query)

        print(f"\nIntent: {result.get('intent', 'N/A')}")
        print(f"\nReasoning steps:")
        for step in result.get("reasoning_steps", []):
            print(f"  {step}")

        print(f"\nFinal answer:")
        print(result.get("answer", "No answer"))

        print(f"\nIterations: {result.get('iterations', 0)}")
