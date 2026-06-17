# Selene 情感支持助手 & 水豚噜噜桌面宠物

简体中文 | [English](./README_EN.md)

---

## 项目简介

**Selene** 是一个基于大语言模型的AI情感支持助手系统，集成可爱的**水豚噜噜（Lulu）桌面宠物**，为用户提供温暖、私密、随时可及的心理健康支持服务。

> Selene（塞勒涅）：希腊神话中的月亮女神，象征温柔与陪伴。

### 核心功能

- 🤖 **AI对话**：基于Qwen和Blenderbot大语言模型，提供智能情感支持
- 🛡️ **安全检测**：内置风险内容识别，自动触发心理危机干预
- 🐾 **桌面宠物**：可爱水豚噜噜全程陪伴，支持交互和游戏
- ⏱️ **专注模式**：番茄工作法计时，桌面宠物陪你专注
- 🎮 **内置游戏**：打地鼠、贪吃蛇、2048、像素鸟四款经典游戏
- 💬 **心情打卡**：记录每日情绪，建立情绪觉察习惯

---

## 界面预览

### Selene AI聊天界面

```
┌──────────┬─────────────────────────────────┬───────────┐
│ 品牌区域  │         欢迎语区域              │ 快捷指令  │
│          │                                 │           │
│ 会话列表  │    [AI消息气泡]                │ 心情打卡  │
│          │                                 │           │
│ 新建对话  │    [用户消息气泡]              │ 正念冥想  │
│          │                                 │           │
│ 启动噜噜  │    [AI消息气泡]                │ 呼吸放松  │
│          │                                 │           │
│          ├─────────────────────────────────┤           │
│          │  [输入框]              [发送]   │           │
└──────────┴─────────────────────────────────┴───────────┘
```

> **提示**：此处需要插入Selene AI聊天界面的截图

### 水豚噜噜桌面宠物

> **提示**：此处需要插入水豚噜噜桌面宠物的截图，显示宠物在桌面上行走的动画状态

### 专注计时器

> **提示**：此处需要插入专注计时器的截图，显示倒计时浮窗界面

---

## 技术栈

| 类别 | 技术 |
|------|------|
| Web框架 | Flask 3.0+ |
| 前端 | HTML5 + CSS3 + JavaScript |
| 深度学习 | PyTorch 2.1+ |
| 大语言模型 | Qwen-0.5B + Blenderbot-400M |
| 桌面GUI | PySide6 (Qt for Python) |
| 数据库 | SQLite3 |
| 模型工具 | Transformers 4.30+ |

---

## 快速开始

### 环境要求

- Windows 10/11
- Python 3.9 - 3.12
- Anaconda（推荐）

### 方式一：Flask AI聊天应用

```powershell
# 1. 克隆项目
git clone https://github.com/north-cell/lulu_DeskTopPet.git
cd lulu_DeskTopPet

# 2. 创建并激活环境
conda create -n emotional python=3.11
conda activate emotional

# 3. 安装依赖
pip install flask torch transformers PySide6

# 4. 运行Flask应用
python flask_app_v4.py
```

访问 http://localhost:5000 开始使用。

### 方式二：桌面宠物（独立运行）

```powershell
# 使用Anaconda环境
conda activate emotional

# 运行桌面宠物
python run_lulu_pet.py
```

## 使用指南

### AI聊天功能

**发送消息**

1. 在输入框中输入你想说的话
2. 点击发送按钮或按Enter键
3. AI会实时流式回复你

**语言自动切换**

- 系统自动检测输入语言
- 中文 → Qwen-0.5B 模型
- 英文 → Blenderbot-400M 模型

**快捷指令**

| 指令 | 功能 |
|------|------|
| 正念冥想 | 引导进行5分钟正念练习 |
| 呼吸放松 | 教授呼吸调节技巧 |
| 我想倾诉 | 开放性倾诉入口 |
| 日记反思 | 结构化日记对话 |

**心情打卡**

1. 在右侧栏选择当前心情
2. 点击确认提交
3. 系统记录你的情绪状态

### 桌面宠物交互

**鼠标操作**

| 操作 | 效果 |
|------|------|
| 左键单击 | 触发一次互动动画 |
| 左键拖拽 | 拎起噜噜，松手后下落 |
| 双击 | 播放表情包GIF |
| 右键 | 打开功能菜单 |

**右键菜单功能**

| 菜单项 | 说明 |
|--------|------|
| 专注模式 | 开始计时专注工作 |
| 休息 | 让噜噜休息睡觉 |
| 签订契约 | 自定义噜噜对你的称呼 |
| 更换形象 | 切换不同外观的皮肤 |
| 小游戏 | 打地鼠/贪吃蛇/2048/Flappy |
| 暂停移动 | 停止噜噜的移动 |
| 置顶 | 保持窗口置顶显示 |
| 退出 | 关闭噜噜 |

### 专注模式

1. 通过右键菜单进入专注模式
2. 噜噜会移动到右下角陪伴
3. 头顶显示正计时器
4. 双击计时器或选择结束专注即可退出
5. 专注记录可在菜单中查看

### 签订契约

1. 右键 → 签订契约
2. 输入你想让噜噜叫你的名字（最多12字）
3. 确认后，气泡中的"shouting"会替换为你的称呼
4. 称呼会保存，下次启动自动生效

### 内置游戏

**打噜鼠**：在60秒内尽可能多地点击出现的噜噜

**贪吃噜**：控制蛇吃到更多桔子，不要撞墙或撞到自己

**2048噜**：滑动合并数字方块，目标是达到2048

**Flappy Lulu**：控制像素噜噜穿过管道得分

> 专注模式下游戏入口会自动隐藏

---

## 安全机制

系统内置四类风险内容的关键词检测：

| 风险类型 | 关键词示例 | 干预方式 |
|----------|-----------|----------|
| 自伤风险 | 自杀、自残 | 显示心理援助热线 |
| 伤害他人 | 报复、伤害 | 引导冷静呼吸 |
| 绝望情绪 | 毫无希望 | 表达陪伴意愿 |
| 惊恐发作 | 喘不过气 | 5-4-8呼吸法引导 |

检测到风险内容时，系统会立即返回干预话术，引导用户寻求帮助或使用简单的自助技术。

---

## 项目结构

```
lulu_DeskTopPet-main/
├── flask_app_v4.py              # Flask AI聊天后端
├── run_lulu_pet.py              # 桌面宠物入口
│
├── lulu_pet/                    # 桌面宠物模块
│   ├── app.py                   # 主应用入口
│   ├── controller.py            # 动作控制器
│   ├── pet_window.py            # 主窗口
│   ├── bubble.py                # 对话气泡
│   ├── focus_timer.py           # 专注计时器
│   ├── tray.py                  # 系统托盘
│   ├── settings.py              # 设置存储
│   └── games/                   # 小游戏
│       ├── flappy_lulu.py
│       ├── greedy_lulu.py
│       ├── lulu_2048.py
│       └── whack_lulu.py
│
└── tests/                       # 测试文件
```

---

## 配置说明

### Flask应用配置

主要配置项在 `flask_app_v4.py` 顶部：

```python
DB_PATH = "../traecoder/chat_history.db"  # 数据库路径
MODEL_NAME_QWEN = r"C:\Users\XYK\.cache\..."  # Qwen模型路径
MODEL_NAME_BLENDERBOT = "facebook/blenderbot-400M-distill"  # Blenderbot
```

### 桌面宠物配置

配置文件位置：`config/settings.json`

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| window_size | [184, 151] | 窗口大小 |
| always_on_top | true | 是否置顶 |
| speech_interval_seconds | 45 | 对话气泡间隔 |
| edge_snap | true | 边缘吸附 |
| motion_speed_percent | 100 | 移动速度 |
| contract_name | "shouting" | 契约称呼 |

---

## 依赖安装

```powershell
# 创建环境
conda create -n emotional python=3.11
conda activate emotional

# 安装核心依赖
pip install flask>=3.0.0
pip install torch>=2.1.0
pip install transformers>=4.30.0
pip install PySide6>=6.5.0

# 可选依赖
pip install pillow>=10.0.0  # GIF支持
```

---

## 常见问题

**Q: 启动后提示"模型未加载"**
A: 检查PyTorch和Transformers版本，确保网络正常可下载模型。

**Q: 桌面宠物无法显示透明效果**
A: 更新显卡驱动，或在部分不支持的显卡上可能无法显示透明。

**Q: 专注模式计时器不显示**
A: 检查PySide6是否正确安装，尝试重新安装。

**Q: 如何修改噜噜的称呼**
A: 右键 → 签订契约 → 输入新称呼 → 确认。

**Q: 噜噜启动后不移动**
A: 检查是否处于休息模式，右键菜单选择恢复移动。

---

## 更新日志

### v0.1.0 (2026-05)

- 初始版本发布
- AI情感支持聊天功能
- 水豚噜噜桌面宠物
- 专注模式和游戏集成

---

## 致谢

本项目使用了以下开源项目：

- [Qwen](https://github.com/QwenLM/Qwen) - 阿里云通义千问
- [Blenderbot](https://github.com/facebookresearch/BlenderBot) - Facebook AI
- [Transformers](https://github.com/huggingface/transformers) - HuggingFace
- [PySide6](https://doc.qt.io/qtforpython/) - Qt for Python

---

## 免责声明

本项目仅供学习和研究使用，不构成专业心理咨询或医疗服务。如有严重心理困扰，请寻求专业心理咨询师或医疗机构的帮助。

**紧急求助**：如需心理危机帮助，请拨打心理援助热线 400-161-9995（24小时）。

---

## License

MIT License

---

**Star⭐**: 如果这个项目对你有帮助，欢迎给个Star！

**Issue**: 如有问题或建议，请提交Issue

**Pull Request**: 欢迎提交Pull Request贡献代码
