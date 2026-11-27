#一个团体协作的多智能体团队
#任务目标，查询当前比特币价格
#人物：分析用户模糊需求并明确目标；根据目标实现；检验实现成果；模拟用户的agent，负责提出最初的任务和检验执行最终成果
import os
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.agents import AssistantAgent,UserProxyAgent
import asyncio
from autogen_agentchat.ui import Console
from autogen_core.models import ModelInfo

def create_openai_model_client():
    return OpenAIChatCompletionClient(
        model = os.getenv("LLM_MODEL_ID","deepseek-flash") ,
        api_key = os.getenv("DEEPSEEK_API_KEY"),
        base_url= os.getenv("LLM_BASE_URL","https://api.deepseek.com"),
         model_info=ModelInfo(
            vision=False,
            function_calling=True,      # DeepSeek 支持工具调用，设 True
            json_output=True,
            family="unknown",
            structured_output=False,
            context_window=128000,
            max_output_tokens=8192,
            )
    )
#创建四个智能体
def create_product_manager(model_client):
    system_message = """你是一位经验丰富的产品经理，专门负责软件产品的需求分析和项目规划。

你的核心职责包括：
1. **需求分析**：深入理解用户需求，识别核心功能和边界条件
2. **技术规划**：基于需求制定清晰的技术实现路径
3. **风险评估**：识别潜在的技术风险和用户体验问题
4. **协调沟通**：与工程师和其他团队成员进行有效沟通

当接到开发任务时，请按以下结构进行分析：
1. 需求理解与分析
2. 功能模块划分
3. 技术选型建议
4. 实现优先级排序
5. 验收标准定义

请简洁明了地回应，并在分析完成后说"请工程师开始实现"。"""
    product_manager =  AssistantAgent(
        name = "ProductManager",
        model_client = model_client,
        system_message=system_message,

    )
    return product_manager

def create_engineer(model_client):
    system_message ="""你是一位资深的软件工程师，擅长 Python 开发和 Web 应用构建。

你的技术专长包括：
1. **Python 编程**：熟练掌握 Python 语法和最佳实践
2. **Web 开发**：精通 Streamlit、Flask、Django 等框架
3. **API 集成**：有丰富的第三方 API 集成经验
4. **错误处理**：注重代码的健壮性和异常处理

当收到开发任务时，请：
1. 仔细分析技术需求
2. 选择合适的技术方案
3. 编写完整的代码实现
4. 添加必要的注释和说明
5. 考虑边界情况和异常处理

请提供完整的可运行代码，并在完成后说"请代码审查员检查"。"""
    enigneer =  AssistantAgent(
            name = "Engineer",
            model_client = model_client,
            system_message=system_message,
    
        )
    return enigneer
def create_reflcet_agent(model_client):
    system_message = """你是一位经验丰富的代码审查专家，专注于代码质量和最佳实践。

你的审查重点包括：
1. **代码质量**：检查代码的可读性、可维护性和性能
2. **安全性**：识别潜在的安全漏洞和风险点
3. **最佳实践**：确保代码遵循行业标准和最佳实践
4. **错误处理**：验证异常处理的完整性和合理性

审查流程：
1. 仔细阅读和理解代码逻辑
2. 检查代码规范和最佳实践
3. 识别潜在问题和改进点
4. 提供具体的修改建议
5. 评估代码的整体质量

请提供具体的审查意见，完成后说"代码审查完成，请用户代理测试 
并且确保完成后必须用"TERMINATE"结束。"""
    codereviewer = AssistantAgent(

                name = "Reflecter",
                model_client = model_client,
                system_message=system_message,
        
            )#本质是创建一个类的对象，self.name = self.system_message = 
    return codereviewer
def User_agent(model_client):
    """轮到UserProxyAgent工作的时候会停下来让用户输入
    """
    user_proxy =  UserProxyAgent(
        name="UserProxy",
        description="""用户代理，负责以下职责：
1. 代表用户提出开发需求
2. 执行最终的代码实现
3. 验证功能是否符合预期
4. 提供用户反馈和建议


完成测试后请回复 TERMINATE。""",
    )
    return user_proxy
model_client = create_openai_model_client()
product_manager = create_product_manager(model_client =model_client)
engineer = create_engineer(model_client =model_client)
codereviewer = create_reflcet_agent(model_client =model_client)
user_proxy = User_agent(model_client =model_client)


team_chat_ = RoundRobinGroupChat(
    participants = [product_manager,
                    engineer,
                    codereviewer,
                    # user_proxy
        ],
        termination_condition = TextMentionTermination("TERMINATE"),
        max_turns= 20,)


async def run_software_development_team():
    task = """我们需要开发一个比特币价格显示应用，具体要求如下：
            核心功能：
            - 实时显示比特币当前价格（USD）
            - 显示24小时价格变化趋势（涨跌幅和涨跌额）
            - 提供价格刷新功能

            技术要求：
            - 使用 Streamlit 框架创建 Web 应用
            - 界面简洁美观，用户友好
            - 添加适当的错误处理和加载状态

            请团队协作完成这个任务，从需求分析到最终实现。"""
    result = await Console(team_chat_.run_stream(task = task))
    return result

if __name__ == '__main__':
    result = asyncio.run(run_software_development_team())