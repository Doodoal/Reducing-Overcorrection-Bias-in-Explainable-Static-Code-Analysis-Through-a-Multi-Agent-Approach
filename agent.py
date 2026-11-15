from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from models import Model

class AgentType:
    PROSECUTION = "prosecution"
    DEFENSE = "defense"
    JUDGE = "judge"



class Agent:
    name: str 
    model_name: str
    model_provider: str
    type: AgentType
    description: str 
    system_prompt: str | None
    base_prompt: str 
    call_count: int
    chains: dict
   

    def __init__(self, model):
        self.model = init_chat_model(
            model.name,
            model_provider=model.provider
        )
        self.model_provider = model.provider
        self.model_name = model.name
       
      
        self.base_chain = self.create_chain(self.base_prompt)
        self.call_count = 0
        self.chains = {'base': self.base_chain}

    def create_prompt_template(self, prompt):
        messages = []

        if getattr(self, "system_prompt", None):
            messages.append(("system", self.system_prompt))

        messages.append(MessagesPlaceholder(variable_name="history"))
        messages.append(("human", prompt))

        return ChatPromptTemplate.from_messages(messages)


    def create_chain(self, prompt):
        prompt_template = self.create_prompt_template(prompt)
        return prompt_template | self.model


    def invoke(self, chain, inputs, history):
        self.call_count += 1
        return chain.invoke({
            **inputs,
            "history": history
        })