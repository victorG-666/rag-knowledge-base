from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from config import VOLC_API_KEY_CHAT, VOLC_MODEL_NAME, VOLC_BASE_URL
from .vector_store import VectorStoreManager
import os

class QAChain:
    def __init__(self):
        # 对话模型专用对话Key
        self.llm = ChatOpenAI(
            api_key=VOLC_API_KEY_CHAT,
            base_url=VOLC_BASE_URL,
            model=VOLC_MODEL_NAME,
            temperature=0,
            max_tokens=2048
        )
        self.vector_store_manager = VectorStoreManager()
        
        # 问答提示词
        self.prompt_template = """
        你是一个专业的知识库问答助手。请严格基于以下提供的上下文内容回答用户的问题。
        
        重要规则：
        1. 只能使用上下文中明确提到的信息
        2. 如果上下文中没有相关信息，请明确回答："我无法从提供的文档中找到相关信息"
        3. 回答要简洁、准确，不要编造内容
        
        上下文：
        {context}
        
        用户问题：{question}
        
        回答：
        """
        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "question"]
        )
    
    def answer_question(self, question):
        retriever = self.vector_store_manager.as_retriever()
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt}
        )
        result = qa_chain.invoke({"query": question})
        
        # 整理来源文档信息
        source_docs = []
        for doc in result["source_documents"]:
            source_docs.append({
                "page_content": doc.page_content,
                "source": os.path.basename(doc.metadata.get("source", "未知")),
                "page": doc.metadata.get("page", 0)
            })
        
        return {
            "answer": result["result"],
            "source_documents": source_docs
        }