# main.py
import os
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from typing import List, Dict, Any
# 加载 .env 文件
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

# 添加CORS中间件以允许前端访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该指定具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# 初始化OpenAI客户端
client = OpenAI(
    api_key=os.getenv("DASH_SCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

@app.post("/chat")
async def chat_stream(request: ChatRequest):
    def generate():
        # 用于存储所有返回值的列表
        all_responses = []
        full_content = ""

        try:
            completion = client.chat.completions.create(
                model="qwen-plus",
                messages=[msg.dict() for msg in request.messages],
                stream=True,
                stream_options={"include_usage": True}
            )
            
            for chunk in completion:
                chunk_data = chunk.model_dump()
                all_responses.append(chunk_data)
                
                # 提取内容并组合
                if chunk_data.get("choices") and len(chunk_data["choices"]) > 0:
                    delta = chunk_data["choices"][0].get("delta", {})
                    if delta and "content" in delta and delta["content"]:
                        full_content += delta["content"]


                yield f"data: {json.dumps(chunk.model_dump(), default=str)}\n\n"

        # 打印统计信息
            print(f"\n统计信息:")
            print(f"- 总响应块数: {len(all_responses)}")
            print(f"- 完整内容长度: {len(full_content)} 字符")
            print(f"- 完整内容: {full_content}")

        except Exception as e:
            error_response = {
                "error": str(e)
            }
            yield f"data: {json.dumps(error_response)}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")

@app.get("/")
async def root():
    return {"message": "AI Chat API is running"}


# 启动
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)