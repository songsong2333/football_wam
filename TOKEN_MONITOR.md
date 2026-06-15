# Claude Code Token Monitor

一组用于查看 Claude Code Token 使用情况的工具。

## 工具说明

### 1. token_context.py - Token 上下文分析器

显示 Claude Code 各模型的 Token 限制和使用指南。

```bash
python3 token_context.py
```

### 2. token.sh - Shell 版本监控器

快速查看 Token 限制和换算参考。

```bash
./token.sh
```

### 3. token_monitor.py - Token 使用监控器

尝试从 Claude Code 日志中提取实际的 Token 使用情况。

```bash
python3 token_monitor.py
```

## Token 限制参考

| 模型 | Token 限制 | 说明 |
|------|-----------|------|
| claude-opus-4-6 | 1,000,000 | 当前使用，适合大型项目 |
| claude-sonnet-4-6 | 200,000 | 平衡性能 |
| claude-haiku-4-5 | 200,000 | 快速响应 |

## Token 换算参考

- 1 token ≈ 4 英文字符 / 2 中文字符
- 1 行代码 ≈ 10-20 tokens
- 1 页代码 ≈ 300-500 tokens
- 1KB 文件 ≈ 250-400 tokens
- 1MB 代码 ≈ 200K-300K tokens

## 在 Claude Code 中直接使用

你可以直接问我：
- "当前token使用情况"
- "还有多少token"
- "查看上下文信息"

我可以基于当前会话的压缩状态提供信息。