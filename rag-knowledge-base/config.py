import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 对话模型配置
VOLC_API_KEY_CHAT = os.getenv("VOLC_API_KEY_CHAT")
VOLC_MODEL_NAME = os.getenv("VOLC_MODEL_NAME")

# 嵌入模型配置
VOLC_API_KEY_EMBEDDING = os.getenv("VOLC_API_KEY_EMBEDDING")
VOLC_EMBEDDING_MODEL = os.getenv("VOLC_EMBEDDING_MODEL")

# 公共配置
VOLC_BASE_URL = os.getenv("VOLC_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "knowledge_base")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))

# 创建必要的目录
os.makedirs(CHROMA_PERSIST_DIRECTORY, exist_ok=True)
os.makedirs("./data/pdfs", exist_ok=True)