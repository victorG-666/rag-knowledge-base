from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from rag.vector_store import VectorStoreManager
from rag.qa_chain import QAChain
import os
import traceback
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

app = FastAPI(title="RAG 智能问答系统", version="1.0")

# 确保文件夹存在
os.makedirs("./data/pdfs", exist_ok=True)
os.makedirs("./data/chroma_db", exist_ok=True)

# 初始化向量存储和问答链（加上异常捕获）
try:
    vector_store_manager = VectorStoreManager()
    qa_chain = QAChain()
    print("✅ 服务初始化成功")
except Exception as e:
    print(f"❌ 服务初始化失败: {str(e)}")
    print(f"❌ 错误堆栈: {traceback.format_exc()}")
    raise RuntimeError("服务初始化失败，请检查配置") from e

# 上传PDF文件接口（带完整错误日志）
@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        # 1. 检查文件类型
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="只支持上传PDF文件")
        
        # 2. 保存文件
        file_path = os.path.join("./data/pdfs", file.filename)
        print(f"📄 正在保存文件: {file_path}")
        with open(file_path, "wb") as f:
            f.write(await file.read())
        
        # 3. 加载并分割PDF
        print(f"📖 正在加载PDF文档: {file_path}")
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        print(f"✂️ 文档共 {len(documents)} 页，正在分割...")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        texts = text_splitter.split_documents(documents)
        print(f"📊 分割完成，共 {len(texts)} 个文本块")
        
        # 4. 添加到向量库
        print(f"🔍 正在向量化并写入数据库...")
        vector_store_manager.add_documents(texts)
        print(f"✅ 文件上传并处理完成: {file.filename}")
        
        return {"status": "success", "filename": file.filename, "chunks": len(texts)}
    
    except Exception as e:
        print(f"❌ 上传失败: {str(e)}")
        print(f"❌ 错误类型: {type(e).__name__}")
        print(f"❌ 错误堆栈: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"文件处理失败: {str(e)}") from e

# 问答接口（带错误日志）
@app.get("/api/ask")
async def ask_question(question: str):
    try:
        print(f"💬 收到问题: {question}")
        result = qa_chain.answer_question(question)
        print(f"✅ 回答成功")
        return {"status": "success", **result}
    except Exception as e:
        print(f"❌ 问答失败: {str(e)}")
        print(f"❌ 错误堆栈: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"问答失败: {str(e)}") from e

# 健康检查接口
@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "RAG 服务运行正常"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)