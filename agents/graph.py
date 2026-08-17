# agents/graph.py
# 基于你现有的 SearchAgent / ReaderAgent / AnalystAgent / WriterAgent，
# 用 LangGraph StateGraph 重新组织，替代 orchestrator.py 里的线性调用。
#
# 核心变化：
# 1. TypedDict State 贯穿全流程，取代四个类之间手动传参
# 2. 新增 Critic 反思节点 + 条件边，形成真正的"环"（覆盖不够就打回重新检索）
# 3. 新增 FactCheck 节点，对 Writer 的产出做事实核查，不通过则打回重写
# 4. 用 checkpointer 支持中断恢复（对应你项目里 chroma_db 已经是持久化的，
#    但 orchestrator 的执行状态之前完全没有持久化）

from typing import TypedDict, List, Dict, Annotated
import operator

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

from agents.search_agent import SearchAgent
from agents.reader_agent import ReaderAgent
from agents.analyst_agent import AnalystAgent
from agents.writer_agent import WriterAgent
from agents.critic_agent import CriticAgent
from agents.fact_check_agent import FactCheckAgent


# ---------- 1. 定义贯穿全图的 State ----------
class ResearchState(TypedDict):
    research_question: str
    papers: List[Dict]
    processed_papers: List[Dict]
    analysis: str
    report: str
    coverage_score: float          # Critic 打的覆盖率分，驱动条件边
    retry_count: int                # 防止无限循环
    fact_check_passed: bool
    fact_check_notes: str
    fact_check_retry_count: int   # 新增：专门给fact_check循环用的独立计数器


# ---------- 2. 把现有 Agent 包成图节点 ----------
# 注意：现有的 Agent 类完全不用改，只是在节点函数里调用它们的方法，
# 这样迁移成本最低，你原来的代码资产都保留。

search_agent = SearchAgent()
reader_agent = ReaderAgent()
analyst_agent = AnalystAgent()
writer_agent = WriterAgent()
critic_agent = CriticAgent()
fact_check_agent = FactCheckAgent()


def search_node(state: ResearchState) -> dict:
    papers = search_agent.search(state["research_question"], papers_per_query=3)
    return {"papers": papers}


def read_node(state: ResearchState) -> dict:
    processed = reader_agent.process_papers(state["papers"], max_papers=5)
    return {"processed_papers": processed}


def analyze_node(state: ResearchState) -> dict:
    analysis = analyst_agent.analyze(state["research_question"], state["processed_papers"])
    return {"analysis": analysis}


# ---------- 3. 新增：Critic 反思节点（原项目没有的环） ----------
def critic_node(state: ResearchState) -> dict:
    """
    调用 CriticAgent，让 Claude 真正判断当前分析内容
    是否足够覆盖研究问题。这是真正的 LLM-as-judge 环节。
    """
    result = critic_agent.assess_coverage(
        state["research_question"], state["analysis"], state["processed_papers"]
    )
    print(f"\n🧐 覆盖度评估：{result['coverage']:.2f}")
    if result["missing_aspects"]:
        print(f"   缺失方面：{result['missing_aspects']}")

    return {
        "coverage_score": result["coverage"],
        "retry_count": state.get("retry_count", 0) + 1,
    }


def route_after_critic(state: ResearchState) -> str:
    """条件边：覆盖不够且还没超过重试上限，就打回搜索节点补充检索"""
    if state["coverage_score"] < 0.6 and state["retry_count"] < 2:
        return "search"
    return "write"


def write_node(state: ResearchState) -> dict:
    report = writer_agent.write_report(
        state["research_question"], state["processed_papers"], state["analysis"]
    )
    return {"report": report}


# ---------- 4. 新增：Fact-Check 节点（原项目没有的闭环） ----------
def fact_check_node(state: ResearchState) -> dict:
    """
    调用 FactCheckAgent，从报告中抽取关键表述，
    逐条回查向量库，判断是否有原文支撑。
    """
    result = fact_check_agent.check_report(
        state["report"], reader_agent, state["processed_papers"])

    print(f"\n🔎 事实核查通过率：{result['pass_rate']:.0%}")
    for d in result.get("details", []):
        mark = "✅" if d["supported"] else "❌"
        print(f"   {mark} {d['claim']}")

    return {
        "fact_check_passed": result["passed"],
        "fact_check_notes": f"通过率 {result['pass_rate']:.0%}",
        "fact_check_retry_count": state.get("fact_check_retry_count", 0) + 1,  # 新增这行
    }

def route_after_fact_check(state: ResearchState) -> str:
    if not state["fact_check_passed"] and state.get("fact_check_retry_count", 0) < 2:
        return "write"
    return "end"


# ---------- 5. 组装图 ----------
def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("search", search_node)
    graph.add_node("read", read_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("critic", critic_node)
    graph.add_node("write", write_node)
    graph.add_node("fact_check", fact_check_node)

    graph.set_entry_point("search")
    graph.add_edge("search", "read")
    graph.add_edge("read", "analyze")
    graph.add_edge("analyze", "critic")

    # 关键：条件边，形成真正的循环（覆盖不够 -> 回到 search）
    graph.add_conditional_edges(
        "critic", route_after_critic, {"search": "search", "write": "write"}
    )

    graph.add_edge("write", "fact_check")

    # 关键：第二个循环（事实核查不过 -> 回到 write 重写）
    graph.add_conditional_edges(
        "fact_check", route_after_fact_check, {"write": "write", "end": END}
    )

   # 持久化功能先注释掉，等骨架跑通了再加回来
    # checkpointer = SqliteSaver.from_conn_string("research_checkpoints.db")
    # return graph.compile(checkpointer=checkpointer)
    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    config = {"configurable": {"thread_id": "demo-1"}}

    result = app.invoke(
        {
            "research_question": "RAG retrieval augmented generation latest advances",
            "papers": [],
            "processed_papers": [],
            "analysis": "",
            "report": "",
            "coverage_score": 0.0,
            "retry_count": 0,
            "fact_check_passed": False,
            "fact_check_notes": "",
            "fact_check_retry_count": 0,
        },
        config=config,
    )

    print(result["report"][:1000])