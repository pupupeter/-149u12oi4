""""
個人 LINE AI 助理(Gemini 版)
流程:LINE Webhook -> 驗證簽名 -> 取出訊息 -> 呼叫 Gemini API -> reply 回 LINE
"""

import os
from collections import defaultdict

from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from linebot.v3 import WebhookHandler
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (
    Configuration,
    ApiClient,
    MessagingApi,
    ReplyMessageRequest,
    TextMessage,
)
from linebot.v3.webhooks import MessageEvent, TextMessageContent
from google import genai
from google.genai import types

# ── 環境變數(本機從 .env 讀取;部署平台上直接設定環境變數)──────
load_dotenv()
LINE_CHANNEL_SECRET = os.environ["LINE_CHANNEL_SECRET"]
LINE_CHANNEL_ACCESS_TOKEN = os.environ["LINE_CHANNEL_ACCESS_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

# ── 系統提示詞:在這裡定義你的 AI 助理個性 ──────────────────
SYSTEM_PROMPT = """你是我的個人 AI 助理,透過 LINE 和我對話。
- 用繁體中文回答,語氣自然、簡潔
- 因為是通訊軟體,回覆盡量短,除非我要求詳細說明
- 可以適度使用 emoji,但不要過量"""

MODEL = "gemini-3.5-flash"    # 免費層可用;想更省額度可改 "gemini-2.5-flash-lite"
MAX_HISTORY_TURNS = 10        # 記住最近幾輪對話(一輪 = 一問一答)

# ── 初始化 ──────────────────────────────────────────────
app = FastAPI()
handler = WebhookHandler(LINE_CHANNEL_SECRET)
line_config = Configuration(access_token=LINE_CHANNEL_ACCESS_TOKEN)
gemini = genai.Client(api_key=GEMINI_API_KEY)

# 對話記憶(記憶體版:重啟會清空;想永久保存可換成 SQLite/Redis)
# key = LINE user_id
# value = [{"role": "user"/"model", "parts": [{"text": "..."}]}]
conversations: dict[str, list] = defaultdict(list)


def ask_gemini(user_id: str, user_text: str) -> str:
    """把使用者訊息連同歷史對話送給 Gemini,回傳 AI 的回答"""
    history = conversations[user_id]
    history.append({"role": "user", "parts": [{"text": user_text}]})

    try:
        response = gemini.models.generate_content(
            model=MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                max_output_tokens=1024,
            ),
        )
        answer = (response.text or "").strip() or "(我不知道該說什麼 😅)"
    except Exception as e:
        # 失敗時把剛剛加入的 user 訊息移除,避免歷史紀錄壞掉
        history.pop()
        print(f"Gemini API error: {e}")
        return "ㄟ同學因為我出點兒狀況你等一下再用一次拍謝，如果你是吳宥蓁那你就先去滑IG再說"

    history.append({"role": "model", "parts": [{"text": answer}]})

    # 修剪歷史,只保留最近 N 輪,控制 token 用量
    if len(history) > MAX_HISTORY_TURNS * 2:
        conversations[user_id] = history[-MAX_HISTORY_TURNS * 2:]

    return answer


# ── LINE Webhook 入口 ───────────────────────────────────
@app.post("/webhook")
async def webhook(request: Request):
    signature = request.headers.get("X-Line-Signature", "")
    body = (await request.body()).decode("utf-8")
    try:
        handler.handle(body, signature)
    except InvalidSignatureError:
        raise HTTPException(status_code=400, detail="Invalid signature")
    return "OK"


@handler.add(MessageEvent, message=TextMessageContent)
def on_text_message(event: MessageEvent):
    user_id = event.source.user_id
    user_text = event.message.text.strip()

    # 小指令:輸入 /reset 清除記憶
    if user_text == "/reset":
        conversations.pop(user_id, None)
        reply_text = "已清除對話記憶 🧹"
    else:
        reply_text = ask_gemini(user_id, user_text)

    # LINE 單則文字訊息上限 5000 字,超過就切段
    messages = [
        TextMessage(text=reply_text[i:i + 4900])
        for i in range(0, len(reply_text), 4900)
    ][:5]  # reply 一次最多 5 則

    with ApiClient(line_config) as api_client:
        MessagingApi(api_client).reply_message(
            ReplyMessageRequest(
                reply_token=event.reply_token,
                messages=messages,
            )
        )


# 健康檢查(Render 等平台會用到)
@app.get("/")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("AI:app", host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), reload=True)


