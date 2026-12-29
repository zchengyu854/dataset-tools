# dataset-tools 开发记录

- 生产代码位于 `src/dataset_tools/`。用 `.venv/bin/python -m pytest -q` 跑回归测试，用 `.venv/bin/ruff check .` 检查代码。
- 双目审计的黑边检测和 QA 共用一次审计内的候选帧。左右流长度不同时，QA 以较短流为准。视频包计数和时间戳仍需完整扫描。
- LeRobot v3.0 的多个 episode 可以共用一个分片。切分时按起始时间排序，定位游标只能推进到上一段的起点，重叠区间和 B 帧必须保留原有语义。
- Parquet 偏移异常时，按 episode_index 分组必须保留原始行序。校验输出应保留原有告警码、严重程度和详细信息。
- 用 `BENCH_EPISODES=3000 .venv/bin/python -m pytest -qs tests/test_performance.py -k packet_planning` 测量切分规划。该测试模拟了视频输入输出，完整转换速度需另测。
