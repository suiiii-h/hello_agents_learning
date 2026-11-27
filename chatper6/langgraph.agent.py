#对于langgraph的学习
from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages
#先定义全局状态
class SearchState(TypedDict):
    messages:Annotated[list,add_messages]
    user_query:str
    search_query:str
    search_result:str
    final_answer:str
    step:str

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage
from tavily import TavilyClient
import asyncio
load_dotenv()
llm = ChatOpenAI(
    model = os.getenv("LLM_MODEL_ID" or "deepseek-flash"),
    api_key = os.getenv("DEEPSEEK_API_KEY"),
    base_url= os.getenv("LLM_BASE_URL"),
    temperature= 0
)
print(llm)

tavily_client = TavilyClient(api_key = os.getenv("TAVILY_API_KEY"))

def understand_query_node(state:SearchState)->dict:
    """步骤1：理解用户意图并生成搜索关键词
    """
    user_message = state["messages"][-1].content
    understand_prompt = f"""分析用户的查询："{user_message}"
请完成两个任务：
1. 简洁总结用户想要了解什么
2. 生成最适合搜索引擎的关键词（中英文均可，要精准）

格式：
理解：[用户需求总结]
搜索词：[最佳搜索关键词]"""
    response = llm.invoke([SystemMessage(content = understand_prompt)])
    reponse_text = response.content
    print(reponse_text)
    search_query = user_message
    if "搜索词" in reponse_text:
        search_query = reponse_text.split("搜索词")[1].strip() 

    return {"user_query":reponse_text,
            "search_query":search_query,
            "step":"understand",
            "messages":[AIMessage(content=f"我将为您搜索：{search_query}")]
    }



def tavily_search_node(state:SearchState) ->dict:
    """使用tavily搜索引擎搜索
    """
    search_query = state["search_query"] or ""
    try:
        print(f"正在搜索{search_query}")
        response = tavily_client.search(query= search_query,
                                        search_depth="basic",
                                        max_results=5,
                                        include_answer=True
        )
        print(response)
        search_result = (response.get("answer") or "").strip()
        return {
            "search_result":search_result,
            "step":"searched",
            "messages":[AIMessage(content =f"搜索成功！结果为{search_result}")],

        }
    except Exception as e:
        return {
            "search_result":f"搜索失败，原因是{e}",
            "step":"search_failed",
            "messages":[AIMessage(content = "搜索遇到问题")]
        }
def generatr_answer_node(state:SearchState)->dict:
    if state["step"] == "search_failed":
        fallbakc_prompt = f"搜索工具暂时不可用，请基于您的知识回答用户问题：\n用户问题{state["user_query"]}"
        response = llm.invoke([SystemMessage(content = fallbakc_prompt)])
        return response
    else:
        answer_prompt = f"""基于以下搜索结果为用户提供完整、准确的答案：
用户问题：{state['user_query']}
搜索结果：\n{state['search_result']}
请综合搜索结果，提供准确、有用的回答..."""
        response_text = llm.invoke([SystemMessage(content = answer_prompt)])
        return {
            "final_answer":response_text.content,
            "step":"completed",
            "messages":[AIMessage(content=response_text.content)]
        }
from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.memory import InMemorySaver
def create_search_assistant():
    workflow = StateGraph(SearchState)

    workflow.add_node("understand",understand_query_node)
    workflow.add_node("search",tavily_search_node)
    workflow.add_node("answer",generatr_answer_node)
    workflow.add_edge(START,"understand")
    workflow.add_edge("understand","search")
    workflow.add_edge("search","answer")
    workflow.add_edge("answer",END)

    memoery = InMemorySaver()
    app = workflow.compile(checkpointer=memoery)
    return app

async def main():
    if not os.getenv("TAVILY_API_KEY"):
        print("请配置tavily密钥")
        return
    app = create_search_assistant()

    print("🔍 智能搜索助手启动！")
    print("我会使用Tavily API为您搜索最新、最准确的信息")
    print("支持各种问题：新闻、技术、知识问答等")
    print("(输入 'quit' 退出)\n")
    session_count = 0
    

    while True:
        user_input = input("请输入您的问题").strip()
        if user_input.lower() in ["quit","退出","q" ]:
            print("感谢使用！！")
            break
        
        if not user_input:
            continue

        initial_state = {
            "messages":[HumanMessage(content=user_input)],
            "user_query": "",
            "search_query": "",
            "search_results": "",
            "final_answer": "",
            "step": "start",
        
    }
        print(f"开始解决用户问题\n用户问题为：\n{user_input}")
        session_count+=1
        config = {"configurable": {"thread_id": f"search-session-{session_count}"}}


        try:
            async for output in app.astream(initial_state,config= config):
                for node_name,node_output in output.items():

                    if isinstance(node_output,dict) and "messages"in node_output and node_output["messages"]:
                        last_output = node_output["messages"][-1]
                        if isinstance(last_output,AIMessage):
                            if node_name == "understand":
                                print(f"理解阶段,输出为{last_output}")
                            if node_name == "search":
                                print(f"执行阶段，输出为{last_output}")
                            if node_name =="answer":
                                print(f"回答阶段，输出为{last_output}")
        except Exception as e:
            print(f"发生错误{e}，请重新输入您的问题")




if __name__ == "__main__":
    asyncio.run(main())
