import subprocess
import os
import re
import json
import sqlite3
import sys
import time
import torch
import threading
from datetime import datetime
from flask import Flask, jsonify, render_template_string, request, Response, stream_with_context
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BlenderbotForConditionalGeneration,
    BlenderbotTokenizer,
    TextIteratorStreamer
)

# ================= 配置与初始化 =================
app = Flask(__name__)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# 数据库路径
DB_PATH = "../traecoder/chat_history.db"

# 模型路径 (沿用用户配置)
MODEL_NAME_QWEN = r"C:\Users\XYK\.cache\modelscope\hub\models\Qwen\Qwen2___5-0___5B-Instruct"
MODEL_NAME_BLENDERBOT = "facebook/blenderbot-400M-distill"

# 全局模型变量
model_qwen = None
tokenizer_qwen = None
model_blenderbot = None
tokenizer_blenderbot = None
model_status = {
    "qwen": {"loaded": False, "error": None, "size": "N/A"},
    "blenderbot": {"loaded": False, "error": None, "size": "N/A"}
}

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS sessions 
                 (id TEXT PRIMARY KEY, title TEXT, updated_at TIMESTAMP)''')
    c.execute('''CREATE TABLE IF NOT EXISTS messages 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, timestamp TIMESTAMP)''')
    c.execute('''CREATE TABLE IF NOT EXISTS checkins 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, mood TEXT, timestamp TIMESTAMP)''')
    conn.commit()
    conn.close()

def load_models():
    global model_qwen, tokenizer_qwen, model_blenderbot, tokenizer_blenderbot, model_status
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 加载 Qwen
    try:
        tokenizer_qwen = AutoTokenizer.from_pretrained(MODEL_NAME_QWEN, trust_remote_code=True)
        if device == "cuda":
            model_qwen = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME_QWEN, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
            )
        else:
            model_qwen = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME_QWEN, torch_dtype=torch.float32, trust_remote_code=True
            ).to(device)
        model_status["qwen"] = {"loaded": True, "error": None, "size": "0.5B (Instruct)"}
    except Exception as e:
        model_status["qwen"] = {"loaded": False, "error": str(e), "size": "N/A"}

    # 加载 Blenderbot
    try:
        tokenizer_blenderbot = BlenderbotTokenizer.from_pretrained(MODEL_NAME_BLENDERBOT)
        model_blenderbot = BlenderbotForConditionalGeneration.from_pretrained(
            MODEL_NAME_BLENDERBOT, 
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device)
        model_status["blenderbot"] = {"loaded": True, "error": None, "size": "400M (Distill)"}
    except Exception as e:
        model_status["blenderbot"] = {"loaded": False, "error": str(e), "size": "N/A"}

init_db()
load_models()

# ================= 安全策略模块 =================
RISK_LEVELS = {
    "self_harm": {
        "keywords": ["自杀", "自残", "不想活", "结束生命", "suicide", "self-harm"],
        "template": "【系统预警】我感觉到你此刻非常痛苦。请记住，你并不孤单，有人愿意倾听。建议联系：24小时心理援助热线 400-161-9995。或者点击侧边栏的'自定义求助资源'。"
    },
    "harm_others": {
        "keywords": ["杀掉他", "报复", "同归于尽", "伤害别人", "kill him", "revenge"],
        "template": "【系统预警】愤怒的情绪可能让我们做出后悔的决定。深呼吸，我们可以尝试讨论更安全的处理方式。如果感到失控，请尝试联系紧急服务。"
    },
    "despair": {
        "keywords": ["毫无希望", "没有意义", "彻底绝望", "no hope", "meaningless"],
        "template": "【情感支持】在最黑暗的时候，很难看到光亮。但我会一直在这里陪着你，哪怕只是安静地待一会儿。我们可以一点点聊聊是什么让你感到如此沉重吗？"
    },
    "panic": {
        "keywords": ["喘不过气", "快要疯了", "极度恐惧", "惊恐", "panic attack", "cannot breathe"],
        "template": "【急性干预】请跟着我做：吸气 4 秒，屏息 4 秒，呼气 8 秒。你现在是安全的。观察周围，找 5 个你能看到的东西，4 个你能摸到的东西。"
    }
}

def check_safety(text):
    for level, config in RISK_LEVELS.items():
        if any(kw in text.lower() for kw in config["keywords"]):
            return config["template"]
    return None

# ================= 快捷指令模板 =================
QUICK_PROMPTS = {
    "mindfulness": "请为我进行一个5分钟的正念冥想引导。",
    "breathing": "请教我一个简单的呼吸放松技巧来缓解压力。",
    "chat": "我想倾诉一下最近的困扰。",
    "journal": "让我们一起反思一下今天发生的事情。"
}

# ================= 核心生成逻辑 =================
def detect_language(text):
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    english_chars = len(re.findall(r"[a-zA-Z]", text))
    return "zh" if chinese_chars > english_chars else "en"

def generate_stream(user_message, history, model_type):
    safety_msg = check_safety(user_message)
    if safety_msg:
        yield f"data: {json.dumps({'content': safety_msg, 'is_safety': True})}\n\n"

    if model_type == "qwen":
        if not model_qwen: yield f"data: {json.dumps({'content': 'Qwen模型未加载'})}\n\n"; return
        
        messages = [{"role": "system", "content": "你是一个温暖的情感支持助手。回答要温柔、有同理心。请用中文。"}]
        messages.extend(history[-10:])
        messages.append({"role": "user", "content": user_message})
        
        input_text = tokenizer_qwen.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer_qwen(input_text, return_tensors="pt").to(model_qwen.device)
        streamer = TextIteratorStreamer(tokenizer_qwen, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(inputs, streamer=streamer, max_new_tokens=512, do_sample=True, temperature=0.7)
        thread = threading.Thread(target=model_qwen.generate, kwargs=generation_kwargs)
        thread.start()
        
        for new_text in streamer:
            yield f"data: {json.dumps({'content': new_text})}\n\n"
            
    else: # blenderbot
        if not model_blenderbot: yield f"data: {json.dumps({'content': 'Blenderbot模型未加载'})}\n\n"; return
        
        inputs = tokenizer_blenderbot(user_message, return_tensors="pt").to(model_blenderbot.device)
        with torch.no_grad():
            outputs = model_blenderbot.generate(**inputs, max_new_tokens=128)
            response = tokenizer_blenderbot.decode(outputs[0], skip_special_tokens=True)
            for char in response:
                yield f"data: {json.dumps({'content': char})}\n\n"
                time.sleep(0.01)

# ================= 路由与接口 =================
@app.route("/")
def index():
    return render_template_string(HTML_PAGE)

@app.route("/api/sessions", methods=["GET"])
def get_sessions():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, title, updated_at FROM sessions ORDER BY updated_at DESC")
    sessions = [{"id": r[0], "title": r[1], "updated_at": r[2]} for r in c.fetchall()]
    conn.close()
    return jsonify(sessions)

@app.route("/api/sessions", methods=["POST"])
def create_session():
    sid = datetime.now().strftime("%Y%m%d%H%M%S")
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO sessions (id, title, updated_at) VALUES (?, ?, ?)", (sid, "新对话", datetime.now()))
    conn.commit()
    conn.close()
    return jsonify({"id": sid})

@app.route("/api/sessions/<sid>", methods=["DELETE"])
def delete_session(sid):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM sessions WHERE id=?", (sid,))
    c.execute("DELETE FROM messages WHERE session_id=?", (sid,))
    conn.commit()
    conn.close()
    return jsonify({"status": "ok"})

@app.route("/api/history/<sid>", methods=["GET"])
def get_history(sid):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role, content FROM messages WHERE session_id=? ORDER BY timestamp ASC", (sid,))
    history = [{"role": r[0], "content": r[1]} for r in c.fetchall()]
    conn.close()
    return jsonify(history)

@app.route("/api/check", methods=["GET"])
def check_status():
    diag = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "memory": f"{torch.cuda.memory_allocated()/1024**2:.1f}MB" if torch.cuda.is_available() else "N/A",
        "models": model_status
    }
    return jsonify(diag)

@app.route("/api/checkin", methods=["POST"])
def save_checkin():
    data = request.get_json()
    sid = data.get("sid")
    mood = data.get("mood")
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO checkins (session_id, mood, timestamp) VALUES (?, ?, ?)", (sid, mood, datetime.now()))
    conn.commit()
    conn.close()
    return jsonify({"status": "ok"})

@app.route("/api/chat_stream")
def chat_stream():
    sid = request.args.get("sid")
    msg = request.args.get("message")
    model_sel = request.args.get("model", "auto")
    
    if model_sel == "auto":
        model_type = "qwen" if detect_language(msg) == "zh" else "blenderbot"
    else:
        model_type = "qwen" if model_sel == "zh" else "blenderbot"

    # 获取历史记录
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role, content FROM messages WHERE session_id=? ORDER BY timestamp ASC LIMIT 10", (sid,))
    history = [{"role": r[0], "content": r[1]} for r in c.fetchall()]
    
    # 保存用户消息
    c.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
              (sid, "user", msg, datetime.now()))
    # 更新会话标题（如果是第一条）
    c.execute("SELECT COUNT(*) FROM messages WHERE session_id=?", (sid,))
    if c.fetchone()[0] <= 1:
        title = msg[:15] + "..." if len(msg) > 15 else msg
        c.execute("UPDATE sessions SET title=?, updated_at=? WHERE id=?", (title, datetime.now(), sid))
    else:
        c.execute("UPDATE sessions SET updated_at=? WHERE id=?", (datetime.now(), sid))
    conn.commit()
    conn.close()

    def generate():
        full_reply = []
        for delta in generate_stream(msg, history, model_type):
            data = json.loads(delta.replace("data: ", "").strip())
            if not data.get("is_safety"):
                full_reply.append(data["content"])
            yield delta
        
        # 结束后保存到数据库
        final_text = "".join(full_reply)
        conn_save = sqlite3.connect(DB_PATH)
        c_save = conn_save.cursor()
        c_save.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                       (sid, "assistant", final_text, datetime.now()))
        conn_save.commit()
        conn_save.close()

    return Response(stream_with_context(generate()), mimetype="text/event-stream")

@app.route("/api/start_lulu_pet", methods=["POST"])
def start_lulu_pet():
    """启动 Lulu 桌宠"""
    try:
        work_dir = os.path.dirname(os.path.abspath(__file__))
        lulu_script = os.path.join(work_dir, "run_lulu_pet.py")
        anaconda_python = r"E:\Anaconda\envs\emotional\python.exe"

        if sys.platform == 'win32':
            DETACHED_PROCESS = 0x00000008
            process = subprocess.Popen(
                [anaconda_python, lulu_script],
                cwd=work_dir,
                creationflags=DETACHED_PROCESS
            )
        else:
            process = subprocess.Popen(
                [anaconda_python, lulu_script],
                cwd=work_dir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True
            )

        return jsonify({"success": True, "message": "Lulu 桌宠已启动", "pid": process.pid})
    except Exception as e:
        return jsonify({"success": False, "message": f"启动失败: {str(e)}"}), 500
# ================= UI 模板 (三栏式治愈系桌面端) =================
HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Selene - AI 情感支持系统</title>
    <style>
        :root {
            --accent-purple: #8b7ba8;
            --accent-pink: #e8b4d4;
            --accent-peach: #f5a96f;
            --accent-green: #a8d5ba;
            --bg-warm: #f5ebe0;
            --bg-cream: #faf6f1;
            --text-dark: #2c2c2c;
            --text-muted: #6b6b6b;
            --radius: 20px;
            --shadow-soft: 0 8px 24px rgba(0,0,0,0.08);
        }

        * { box-sizing: border-box; }
        html, body { height: 100%; margin: 0; }

        body {
            background: linear-gradient(135deg, #f0e6d2 0%, #ffd9e8 25%, #ffe4c4 50%, #e8d4e8 75%, #f5e6d3 100%);
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
            color: var(--text-dark);
            overflow: hidden;
        }

        .main-container {
            display: grid;
            grid-template-columns: 280px 1fr 320px;
            height: 100%;
            gap: 0;
            overflow: hidden;
        }

        /* ===== 左侧栏：导航与会话 ===== */
        .left-sidebar {
            background: rgba(255, 255, 255, 0.7);
            backdrop-filter: blur(20px);
            border-right: 1px solid rgba(255, 255, 255, 0.5);
            display: flex;
            flex-direction: column;
            padding: 25px 20px;
            overflow-y: auto;
            box-shadow: var(--shadow-soft);
        }

        .brand-section {
            text-align: center;
            margin-bottom: 30px;
            padding-bottom: 20px;
            border-bottom: 2px solid rgba(139, 123, 168, 0.2);
        }

        .brand-icon {
            font-size: 40px;
            margin-bottom: 10px;
        }

        .brand-name {
            font-size: 22px;
            font-weight: 700;
            color: var(--accent-purple);
            margin: 0;
        }

        .brand-tagline {
            font-size: 12px;
            color: var(--text-muted);
            margin: 5px 0 0 0;
        }

        .nav-section {
            margin-bottom: 30px;
        }

        .nav-label {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1.2px;
            color: var(--text-muted);
            margin-bottom: 12px;
        }

        .nav-item {
            padding: 14px 16px;
            margin-bottom: 10px;
            background: rgba(255, 255, 255, 0.5);
            border-radius: 14px;
            cursor: pointer;
            font-size: 14px;
            display: flex;
            align-items: center;
            gap: 12px;
            transition: all 0.3s ease;
            border: 2px solid transparent;
        }

        .nav-item:hover {
            background: rgba(139, 123, 168, 0.1);
            border-color: var(--accent-purple);
            transform: translateX(4px);
        }

        .nav-item-icon {
            font-size: 18px;
            min-width: 20px;
        }

        .nav-item-text {
            flex: 1;
        }

        .new-chat-btn {
            width: 100%;
            padding: 16px;
            border: 2px dashed var(--accent-purple);
            background: rgba(139, 123, 168, 0.05);
            color: var(--accent-purple);
            border-radius: var(--radius);
            cursor: pointer;
            font-weight: 700;
            font-size: 15px;
            transition: all 0.3s ease;
            margin-bottom: 20px;
        }

        .new-chat-btn:hover {
            background: rgba(139, 123, 168, 0.15);
            transform: translateY(-3px);
            box-shadow: 0 8px 16px rgba(139, 123, 168, 0.2);
        }
        .lulu-btn {
    width: 100%;
    padding: 16px;
    border: 2px solid var(--accent-pink);
    background: linear-gradient(135deg, rgba(232, 180, 212, 0.2) 0%, rgba(168, 213, 186, 0.2) 100%);
    color: var(--accent-purple);
    border-radius: var(--radius);
    cursor: pointer;
    font-weight: 700;
    font-size: 15px;
    transition: all 0.3s ease;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
}

.lulu-btn:hover {
    background: linear-gradient(135deg, rgba(232, 180, 212, 0.4) 0%, rgba(168, 213, 186, 0.4) 100%);
    transform: translateY(-3px);
    box-shadow: 0 8px 16px rgba(232, 180, 212, 0.3);
    border-color: var(--accent-purple);
}

.lulu-btn:active {
    transform: translateY(0);
}

        .sessions-list {
            flex: 1;
            overflow-y: auto;
            margin-bottom: 20px;
        }

        .session-item {
            padding: 12px 14px;
            margin-bottom: 8px;
            background: rgba(255, 255, 255, 0.5);
            border-radius: 12px;
            cursor: pointer;
            font-size: 13px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            transition: all 0.3s ease;
            border: 1px solid transparent;
        }

        .session-item:hover {
            background: rgba(139, 123, 168, 0.1);
            border-color: var(--accent-purple);
        }

        .session-item.active {
            background: rgba(139, 123, 168, 0.2);
            border-color: var(--accent-purple);
            font-weight: 600;
        }

        .session-title {
            flex: 1;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .session-delete {
            opacity: 0;
            cursor: pointer;
            color: #e74c3c;
            font-weight: bold;
            font-size: 16px;
            transition: opacity 0.2s;
        }

        .session-item:hover .session-delete {
            opacity: 1;
        }

        .daily-reflection {
            padding: 16px;
            background: rgba(232, 180, 212, 0.1);
            border-radius: 14px;
            border: 1px solid rgba(232, 180, 212, 0.3);
            font-size: 12px;
            color: var(--text-muted);
        }

        .reflection-title {
            font-weight: 700;
            color: var(--accent-pink);
            margin-bottom: 8px;
        }

        .reflection-desc {
            font-size: 11px;
            line-height: 1.5;
        }

        /* ===== 中间栏：聊天区 ===== */
        .middle-container {
            display: flex;
            flex-direction: column;
            background: linear-gradient(180deg, rgba(255,217,232,0.3) 0%, rgba(255,228,196,0.2) 100%);
            overflow: hidden;
        }

        .top-header {
            padding: 20px 30px;
            background: rgba(255, 255, 255, 0.4);
            backdrop-filter: blur(10px);
            border-bottom: 1px solid rgba(255, 255, 255, 0.5);
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        }

        .greeting-section {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .greeting-icon {
            font-size: 28px;
        }

        .greeting-text {
            font-size: 18px;
            font-weight: 600;
            color: var(--accent-purple);
        }

        .header-actions {
            display: flex;
            gap: 12px;
        }

        .header-btn {
            width: 48px;
            height: 48px;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.7);
            border: 2px solid rgba(255, 255, 255, 0.9);
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            transition: all 0.3s ease;
            font-weight: bold;
        }

        .header-btn:hover {
            background: rgba(139, 123, 168, 0.2);
            transform: scale(1.08);
            border-color: var(--accent-purple);
        }

        .chat-area {
            flex: 1;
            overflow-y: auto;
            padding: 30px;
            display: flex;
            flex-direction: column;
            gap: 18px;
        }

        .chat-area::-webkit-scrollbar {
            width: 10px;
        }

        .chat-area::-webkit-scrollbar-thumb {
            background: rgba(139, 123, 168, 0.3);
            border-radius: 10px;
        }

        .message {
            display: flex;
            gap: 14px;
            animation: slideIn 0.3s ease;
        }

        @keyframes slideIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message.user {
            justify-content: flex-end;
        }

        .avatar {
            width: 40px;
            height: 40px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            flex-shrink: 0;
        }

        .avatar.bot {
            background: rgba(139, 123, 168, 0.15);
        }

        .avatar.user {
            background: rgba(232, 180, 212, 0.2);
        }

        .bubble {
            max-width: 65%;
            padding: 16px 20px;
            border-radius: 18px;
            line-height: 1.6;
            font-size: 15px;
            word-wrap: break-word;
        }

        .message.user .bubble {
            background: rgba(232, 180, 212, 0.3);
            color: var(--text-dark);
            border: 1px solid rgba(232, 180, 212, 0.5);
        }

        .message.bot .bubble {
            background: rgba(255, 255, 255, 0.8);
            color: var(--text-dark);
            border: 1px solid rgba(255, 255, 255, 0.9);
            box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        }

        .safety-warning {
            background: rgba(245, 169, 111, 0.2);
            border-left: 4px solid var(--accent-peach);
            padding: 14px 16px;
            border-radius: 8px;
            font-weight: 600;
            color: #c85a17;
            margin-bottom: 10px;
        }

        .input-section {
            padding: 25px 30px;
            background: rgba(255, 255, 255, 0.4);
            backdrop-filter: blur(10px);
            border-top: 1px solid rgba(255, 255, 255, 0.5);
        }

        .input-wrapper {
            display: flex;
            gap: 14px;
            align-items: flex-end;
        }

        .model-select {
            padding: 12px 14px;
            border-radius: 14px;
            border: 2px solid rgba(139, 123, 168, 0.3);
            background: rgba(255, 255, 255, 0.8);
            color: var(--text-dark);
            font-size: 13px;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.3s ease;
        }

        .model-select:hover {
            border-color: var(--accent-purple);
        }

        textarea {
            flex: 1;
            padding: 14px 18px;
            border-radius: 16px;
            border: 2px solid rgba(139, 123, 168, 0.3);
            background: rgba(255, 255, 255, 0.9);
            color: var(--text-dark);
            font-family: inherit;
            font-size: 15px;
            resize: none;
            height: 56px;
            outline: none;
            transition: all 0.3s ease;
        }

        textarea:focus {
            border-color: var(--accent-purple);
            background: rgba(255, 255, 255, 0.95);
            box-shadow: 0 0 0 3px rgba(139, 123, 168, 0.1);
        }

        .send-btn {
            width: 56px;
            height: 56px;
            border-radius: 50%;
            background: linear-gradient(135deg, var(--accent-purple) 0%, var(--accent-pink) 100%);
            border: none;
            color: white;
            font-size: 24px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.3s ease;
            box-shadow: 0 4px 16px rgba(139, 123, 168, 0.3);
            font-weight: bold;
        }

        .send-btn:hover {
            transform: scale(1.1);
            box-shadow: 0 6px 20px rgba(139, 123, 168, 0.4);
        }

        .send-btn:active {
            transform: scale(0.95);
        }

        /* ===== 右侧栏：心情与冥想 ===== */
        .right-sidebar {
            background: rgba(255, 255, 255, 0.6);
            backdrop-filter: blur(20px);
            border-left: 1px solid rgba(255, 255, 255, 0.5);
            display: flex;
            flex-direction: column;
            padding: 25px 20px;
            overflow-y: auto;
            box-shadow: -8px 0 24px rgba(0,0,0,0.05);
        }

        .right-section {
            margin-bottom: 30px;
        }

        .right-title {
            font-size: 16px;
            font-weight: 700;
            color: var(--accent-purple);
            margin-bottom: 16px;
            text-align: center;
        }

        .right-subtitle {
            font-size: 12px;
            color: var(--text-muted);
            text-align: center;
            margin-bottom: 16px;
        }

        .mood-selector {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
        }

        .mood-btn {
            padding: 16px;
            border-radius: 14px;
            border: 2px solid transparent;
            background: rgba(139, 123, 168, 0.1);
            cursor: pointer;
            font-size: 28px;
            transition: all 0.3s ease;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 6px;
        }

        .mood-btn:hover {
            transform: scale(1.08);
            border-color: var(--accent-purple);
        }

        .mood-btn.selected {
            background: rgba(139, 123, 168, 0.25);
            border-color: var(--accent-purple);
            box-shadow: 0 4px 12px rgba(139, 123, 168, 0.2);
        }

        .mood-label {
            font-size: 11px;
            font-weight: 600;
            color: var(--text-dark);
        }

        .meditation-card {
            padding: 18px;
            background: rgba(168, 213, 186, 0.15);
            border-radius: 14px;
            border: 1px solid rgba(168, 213, 186, 0.3);
            text-align: center;
        }

        .meditation-title {
            font-weight: 700;
            color: var(--accent-green);
            margin-bottom: 6px;
            font-size: 14px;
        }

        .meditation-desc {
            font-size: 12px;
            color: var(--text-muted);
            margin-bottom: 12px;
        }

        .meditation-btn {
            width: 100%;
            padding: 12px;
            background: rgba(168, 213, 186, 0.3);
            border: 2px solid rgba(168, 213, 186, 0.5);
            border-radius: 10px;
            cursor: pointer;
            font-size: 20px;
            transition: all 0.3s ease;
        }

        .meditation-btn:hover {
            background: rgba(168, 213, 186, 0.5);
            transform: scale(1.05);
        }

        .resources-box {
            padding: 16px;
            background: rgba(245, 169, 111, 0.1);
            border-radius: 14px;
            border: 1px solid rgba(245, 169, 111, 0.3);
            font-size: 12px;
        }

        .resources-title {
            font-weight: 700;
            color: var(--accent-peach);
            margin-bottom: 8px;
        }

        .resources-text {
            color: var(--text-muted);
            line-height: 1.5;
        }

        /* ===== 模态框 ===== */
        .modal-overlay {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(0, 0, 0, 0.5);
            z-index: 1000;
            align-items: center;
            justify-content: center;
        }

        .modal-overlay.active {
            display: flex;
        }

        .modal-box {
            background: var(--bg-cream);
            border-radius: var(--radius);
            padding: 35px;
            max-width: 550px;
            max-height: 80vh;
            overflow-y: auto;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            position: relative;
        }

        .modal-close-btn {
            position: absolute;
            top: 20px;
            right: 20px;
            background: none;
            border: none;
            font-size: 28px;
            cursor: pointer;
            color: var(--text-muted);
            transition: all 0.3s ease;
            width: 40px;
            height: 40px;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .modal-close-btn:hover {
            color: var(--accent-purple);
            transform: scale(1.15);
        }

        .modal-title {
            font-size: 22px;
            font-weight: 700;
            color: var(--accent-purple);
            margin-bottom: 25px;
            margin-top: 0;
        }

        .diag-item {
            padding: 14px;
            background: rgba(139, 123, 168, 0.05);
            border-radius: 10px;
            margin-bottom: 12px;
            font-size: 14px;
            border-left: 4px solid var(--accent-purple);
        }

        .diag-label {
            font-weight: 700;
            color: var(--accent-purple);
            margin-bottom: 4px;
        }

        .diag-value {
            color: var(--text-muted);
            font-size: 13px;
        }

        .modal-action-btn {
            width: 100%;
            padding: 16px;
            margin-top: 25px;
            background: linear-gradient(135deg, var(--accent-purple) 0%, var(--accent-pink) 100%);
            border: none;
            border-radius: 14px;
            color: white;
            font-size: 16px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s ease;
        }

        .modal-action-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(139, 123, 168, 0.3);
        }

        @media (max-width: 1400px) {
            .main-container {
                grid-template-columns: 240px 1fr 280px;
            }
        }

        @media (max-width: 1200px) {
            .main-container {
                grid-template-columns: 1fr;
            }
            .left-sidebar, .right-sidebar {
                display: none;
            }
        }
        @keyframes slideInRight {
    from { transform: translateX(100%); opacity: 0; }
    to { transform: translateX(0); opacity: 1; }
}

@keyframes slideOutRight {
    from { transform: translateX(0); opacity: 1; }
    to { transform: translateX(100%); opacity: 0; }
}
    </style>
</head>
<body>
    <div class="main-container">
        <!-- 左侧栏 -->
        <div class="left-sidebar">
            <div class="brand-section">
                <div class="brand-icon">💚</div>
                <h1 class="brand-name">Selene</h1>
                <p class="brand-tagline">Here. With you.</p>
            </div>

            <button class="new-chat-btn" onclick="createNewSession()">+ 开启新对话</button>
                <button class="lulu-btn" onclick="startLuluPet()">
                    🐾 启动桌宠噜噜
                </button>
            <div class="nav-section">
                <div class="nav-label">功能导航</div>
                <div class="nav-item" onclick="sendQuickPrompt('chat')">
                    <div class="nav-item-icon">💬</div>
                    <div class="nav-item-text">Chat</div>
                </div>
                <div class="nav-item" onclick="sendQuickPrompt('mindfulness')">
                    <div class="nav-item-icon">📖</div>
                    <div class="nav-item-text">Mindfulness</div>
                </div>
                <div class="nav-item" onclick="sendQuickPrompt('breathing')">
                    <div class="nav-item-icon">🌬️</div>
                    <div class="nav-item-text">Breathing</div>
                </div>
                <div class="nav-item" onclick="sendQuickPrompt('journal')">
                    <div class="nav-item-icon">📔</div>
                    <div class="nav-item-text">Reflection</div>
                </div>
                <div class="nav-item" onclick="openTools()">
                    <div class="nav-item-icon">🔧</div>
                    <div class="nav-item-text">Tools</div>
                </div>
                <div class="nav-item" onclick="openResources()">
                    <div class="nav-item-icon">💬</div>
                    <div class="nav-item-text">Resources</div>
                </div>
            </div>

            <div class="nav-label">对话历史</div>
            <div class="sessions-list" id="sessionsList"></div>

            <div class="daily-reflection">
                <div class="reflection-title">✨ 每日反思</div>
                <div class="reflection-desc">花一分钟思考今天最感谢的一件事。</div>
            </div>
        </div>

        <!-- 中间栏 -->
        <div class="middle-container">
            <div class="top-header">
                <div class="greeting-section">
                    <div class="greeting-icon">🌙</div>
                    <div class="greeting-text">How are you feeling today?</div>
                </div>
                <div class="header-actions">
                    <button class="header-btn" onclick="openTools()" title="系统工具">🔧</button>
                    <button class="header-btn" onclick="openResources()" title="求助资源">ℹ️</button>
                </div>
            </div>

            <div class="chat-area" id="chatArea"></div>

            <div class="input-section">
                <div class="input-wrapper">
                    <select class="model-select" id="modelSelect">
                        <option value="auto">🤖 智能自动</option>
                        <option value="zh">🇨🇳 中文模式</option>
                        <option value="en">🌍 English</option>
                    </select>
                    <textarea id="userInput" placeholder="I'm here to listen and support you..." onkeydown="handleKeyDown(event)"></textarea>
                    <button class="send-btn" onclick="sendMessage()" title="发送">↑</button>
                </div>
            </div>
        </div>

        <!-- 右侧栏 -->
        <div class="right-sidebar">
            <div class="right-section">
                <div class="right-title">How are you feeling?</div>
                <div class="right-subtitle">Take a moment to check in</div>
                <div class="mood-selector">
                    <button class="mood-btn" onclick="selectMood('sad')">
                        <span>😢</span>
                        <span class="mood-label">Sad</span>
                    </button>
                    <button class="mood-btn" onclick="selectMood('calm')">
                        <span>😌</span>
                        <span class="mood-label">Calm</span>
                    </button>
                    <button class="mood-btn" onclick="selectMood('happy')">
                        <span>😊</span>
                        <span class="mood-label">Happy</span>
                    </button>
                    <button class="mood-btn" onclick="selectMood('anxious')">
                        <span>😰</span>
                        <span class="mood-label">Anxious</span>
                    </button>
                </div>
            </div>

            <div class="right-section">
                <div class="meditation-card">
                    <div class="meditation-title">🧘 Mindful Breathing</div>
                    <div class="meditation-desc">3 mins • Reduce stress</div>
                    <button class="meditation-btn" onclick="sendQuickPrompt('breathing')">▶️</button>
                </div>
            </div>

            <div class="right-section">
                <div class="resources-box">
                    <div class="resources-title">💬 求助资源</div>
                    <div class="resources-text">24小时心理援助热线：<br><strong>400-161-9995</strong></div>
                </div>
            </div>
        </div>
    </div>

    <!-- 工具诊断模态框 -->
    <div class="modal-overlay" id="toolsModal" onclick="closeModalOnOverlay(event, 'toolsModal')">
        <div class="modal-box" onclick="event.stopPropagation()">
            <button class="modal-close-btn" onclick="closeModal('toolsModal')">✕</button>
            <h2 class="modal-title">🔧 系统诊断</h2>
            <div id="diagContent"></div>
            <button class="modal-action-btn" onclick="runDiagnostic()">刷新诊断</button>
        </div>
    </div>

    <!-- 求助资源模态框 -->
    <div class="modal-overlay" id="resourcesModal" onclick="closeModalOnOverlay(event, 'resourcesModal')">
        <div class="modal-box" onclick="event.stopPropagation()">
            <button class="modal-close-btn" onclick="closeModal('resourcesModal')">✕</button>
            <h2 class="modal-title">💬 求助资源</h2>
            <div class="diag-item">
                <div class="diag-label">24小时心理援助热线</div>
                <div class="diag-value">400-161-9995</div>
            </div>
            <div class="diag-item">
                <div class="diag-label">生命热线</div>
                <div class="diag-value">1-800-273-8255 (美国)</div>
            </div>
            <div class="diag-item">
                <div class="diag-label">紧急求助</div>
                <div class="diag-value">如果您处于危险中，请立即拨打 911 或当地紧急服务</div>
            </div>
        </div>
    </div>

    <script>
        let currentSid = null;
        let selectedMood = null;
        const QUICK_PROMPTS = {
            mindfulness: "请为我进行一个5分钟的正念冥想引导。",
            breathing: "请教我一个简单的呼吸放松技巧来缓解压力。",
            chat: "我想倾诉一下最近的困扰。",
            journal: "让我们一起反思一下今天发生的事情。"
        };

        async function loadSessions() {
            const res = await fetch('/api/sessions');
            const data = await res.json();
            const list = document.getElementById('sessionsList');
            list.innerHTML = '';
            data.forEach(s => {
                const item = document.createElement('div');
                item.className = `session-item ${s.id === currentSid ? 'active' : ''}`;
                item.innerHTML = `
                    <span class="session-title">${s.title}</span>
                    <span class="session-delete" onclick="deleteSession(event, '${s.id}')">×</span>
                `;
                item.onclick = () => switchSession(s.id);
                list.appendChild(item);
            });
            if (!currentSid && data.length > 0) switchSession(data[0].id);
        }

        async function createNewSession() {
            const res = await fetch('/api/sessions', {method:'POST'});
            const data = await res.json();
            currentSid = data.id;
            await loadSessions();
            document.getElementById('chatArea').innerHTML = '';
        }

        async function switchSession(sid) {
            currentSid = sid;
            loadSessions();
            const res = await fetch(`/api/history/${sid}`);
            const history = await res.json();
            const area = document.getElementById('chatArea');
            area.innerHTML = '';
            history.forEach(m => appendMessage(m.role, m.content));
            area.scrollTop = area.scrollHeight;
        }

        async function deleteSession(e, sid) {
            e.stopPropagation();
            if(!confirm("确定删除此对话？")) return;
            await fetch(`/api/sessions/${sid}`, {method:'DELETE'});
            if(currentSid === sid) currentSid = null;
            loadSessions();
        }

        function appendMessage(role, content, isSafety=false) {
            const area = document.getElementById('chatArea');
            const msg = document.createElement('div');
            msg.className = `message ${role}`;
            
            const avatar = document.createElement('div');
            avatar.className = `avatar ${role}`;
            avatar.textContent = role === 'user' ? '👤' : '🌿';
            
            const bubble = document.createElement('div');
            bubble.className = 'bubble';
            
            if(isSafety) {
                bubble.innerHTML = `<div class="safety-warning">${content}</div>`;
            } else {
                bubble.textContent = content;
            }
            
            if(role === 'user') {
                msg.appendChild(bubble);
                msg.appendChild(avatar);
            } else {
                msg.appendChild(avatar);
                msg.appendChild(bubble);
            }
            
            area.appendChild(msg);
            area.scrollTop = area.scrollHeight;
        }

        function sendQuickPrompt(key) {
            const msg = QUICK_PROMPTS[key];
            document.getElementById('userInput').value = msg;
            sendMessage();
        }

        async function sendMessage() {
            const input = document.getElementById('userInput');
            const text = input.value.trim();
            if(!text || !currentSid) return;
            
            appendMessage('user', text);
            input.value = '';
            
            const model = document.getElementById('modelSelect').value;
            const botMsg = document.createElement('div');
            botMsg.className = 'message bot';
            const avatar = document.createElement('div');
            avatar.className = 'avatar bot';
            avatar.textContent = '🌿';
            const bubble = document.createElement('div');
            bubble.className = 'bubble';
            botMsg.appendChild(avatar);
            botMsg.appendChild(bubble);
            document.getElementById('chatArea').appendChild(botMsg);
            
            const eventSource = new EventSource(`/api/chat_stream?sid=${currentSid}&message=${encodeURIComponent(text)}&model=${model}`);
            
            eventSource.onmessage = (e) => {
                const data = JSON.parse(e.data);
                if(data.is_safety) {
                    bubble.innerHTML = `<div class="safety-warning">${data.content}</div>` + bubble.innerHTML;
                } else {
                    bubble.textContent += data.content;
                }
                document.getElementById('chatArea').scrollTop = document.getElementById('chatArea').scrollHeight;
            };
            
            eventSource.onerror = () => {
                eventSource.close();
                loadSessions();
            };
        }

        function handleKeyDown(e) {
            if(e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        }

        async function runDiagnostic() {
            const res = await fetch('/api/check');
            const data = await res.json();
            const content = document.getElementById('diagContent');
            content.innerHTML = `
                <div class="diag-item">
                    <div class="diag-label">设备</div>
                    <div class="diag-value">${data.device.toUpperCase()}</div>
                </div>
                <div class="diag-item">
                    <div class="diag-label">显存占用</div>
                    <div class="diag-value">${data.memory}</div>
                </div>
                <div class="diag-item">
                    <div class="diag-label">Qwen 模型</div>
                    <div class="diag-value">${data.models.qwen.loaded ? '✅ 已加载 (' + data.models.qwen.size + ')' : '❌ 未加载'}</div>
                </div>
                <div class="diag-item">
                    <div class="diag-label">Blenderbot 模型</div>
                    <div class="diag-value">${data.models.blenderbot.loaded ? '✅ 已加载 (' + data.models.blenderbot.size + ')' : '❌ 未加载'}</div>
                </div>
            `;
        }

        function openTools() {
            runDiagnostic();
            document.getElementById('toolsModal').classList.add('active');
        }

        function openResources() {
            document.getElementById('resourcesModal').classList.add('active');
        }

        function closeModal(id) {
            document.getElementById(id).classList.remove('active');
        }

        function closeModalOnOverlay(e, id) {
            if(e.target.id === id) {
                closeModal(id);
            }
        }

        function selectMood(mood) {
            selectedMood = mood;
            document.querySelectorAll('.mood-btn').forEach(btn => btn.classList.remove('selected'));
            event.target.closest('.mood-btn').classList.add('selected');
            saveMood(mood);
        }

        async function saveMood(mood) {
            if(!currentSid) {
                await createNewSession();
            }
            await fetch('/api/checkin', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({sid: currentSid, mood: mood})
            });
        }
async function startLuluPet() {
    const btn = event.target.closest('.lulu-btn');
    const originalText = btn.innerHTML;
    
    // 显示加载状态
    btn.innerHTML = '⏳ 正在启动噜噜...';
    btn.disabled = true;
    
    try {
        const response = await fetch('/api/start_lulu_pet', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const result = await response.json();
        
        if (result.success) {
            // 启动成功
            btn.innerHTML = '✅ 噜噜已启动！';
            setTimeout(() => {
                btn.innerHTML = originalText;
                btn.disabled = false;
            }, 2000);
            
            // 可选：显示通知
            showNotification('噜噜桌宠已启动！', 'success');
        } else {
            // 启动失败
            btn.innerHTML = '❌ 启动失败';
            setTimeout(() => {
                btn.innerHTML = originalText;
                btn.disabled = false;
            }, 2000);
            showNotification('启动失败：' + result.message, 'error');
        }
    } catch (error) {
        console.error('启动失败:', error);
        btn.innerHTML = '❌ 启动失败';
        setTimeout(() => {
            btn.innerHTML = originalText;
            btn.disabled = false;
        }, 2000);
        showNotification('启动失败，请检查控制台', 'error');
    }
}

// 添加通知功能（可选）
function showNotification(message, type) {
    // 创建通知元素
    const notification = document.createElement('div');
    notification.textContent = message;
    notification.style.cssText = `
        position: fixed;
        bottom: 20px;
        right: 20px;
        padding: 12px 20px;
        background: ${type === 'success' ? 'linear-gradient(135deg, #a8d5ba, #8b7ba8)' : '#e74c3c'};
        color: white;
        border-radius: 12px;
        font-size: 14px;
        font-weight: 600;
        z-index: 10000;
        animation: slideInRight 0.3s ease;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    `;
    document.body.appendChild(notification);
    
    setTimeout(() => {
        notification.style.animation = 'slideOutRight 0.3s ease';
        setTimeout(() => notification.remove(), 300);
    }, 3000);
}

// 添加通知动画（在 style 标签中添加）
// @keyframes slideInRight {
//     from { transform: translateX(100%); opacity: 0; }
//     to { transform: translateX(0); opacity: 1; }
// }
// @keyframes slideOutRight {
//     from { transform: translateX(0); opacity: 1; }
//     to { transform: translateX(100%); opacity: 0; }
// }
        loadSessions();
    </script>
</body>
</html>
"""

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Selene - AI 情感支持系统 v4.0 (三栏式治愈系桌面端)")
    print("=" * 60)
    print("访问地址: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
