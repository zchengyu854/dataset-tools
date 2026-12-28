# Dataset_Tools

日常数据清洗工具集，覆盖表格/结构化数据、文本/JSONL/LLM 数据集、图像/多模态数据及通用 CLI/测试工具。

## 环境配置

项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 虚拟环境与依赖（定义于 `pyproject.toml` 和 `uv.lock`）：

```bash
uv sync --frozen
```

运行脚本与工具：

```bash
uv run python your_script.py
uv run pytest
uv run ruff check .
```

云端会话会自动执行 `.agents/environment.json` 中的安装命令，并将 `.venv/bin` 加入 `PATH`。
