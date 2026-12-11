# OWASP & Agent Tool Security Quick Checklist

Use this checklist whenever reviewing code that touches filesystem paths, shell execution, network requests, or credentials:

1. **Path Traversal**: Verify user/LLM-supplied paths are resolved and validated with `candidate.relative_to(workspace_root)` before reading or writing.
2. **Command Injection**: Avoid interpolating untrusted strings into `shell=True`; enforce timeouts and output size limits.
3. **Secret Leakage**: Ensure API keys and `.env` values are never logged to stdout, traces, or exception messages.
4. **SSRF / Untrusted URLs**: Validate URL schemes (`http`/`https`), set explicit HTTP timeouts, and bound response sizes.
5. **Deserialization Safety**: Never use `eval()`, `exec()`, or `pickle.loads()` on untrusted input; prefer `json.loads()` or `ast.parse()` whitelists.
