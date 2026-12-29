# dataset-tools 开发记录

- 用 `.venv/bin/python -m pytest -q` 跑回归测试，用 `.venv/bin/ruff check .` 检查代码。
- 双目审计的视频包计数和时间戳仍需完整扫描，不可改为抽样估算。
- 校验输出应保留原有告警码、严重程度和详细信息契约。
- 用 `BENCH_EPISODES=3000 .venv/bin/python -m pytest -qs tests/test_performance.py -k packet_planning` 测量切分规划。该测试模拟了视频输入输出，完整转换速度需另测。
