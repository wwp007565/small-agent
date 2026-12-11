---
name: code-review
description: >
  Systematic code review workflow for Python/TypeScript files focusing on correctness,
  edge cases, security, error handling, and maintainability. Use whenever the user asks
  to review code, audit a module, or check for bugs before committing.
tags: [review, quality, security]
---

# Code Review SOP

When reviewing code in this workspace, follow these steps strictly:

1. **Read the actual code first**: Never review from memory. Use `read_file` on the target file(s) and check callers/tests if relevant.
2. **Check 4 core dimensions**:
   - **Correctness & Edge Cases**: boundary values, `None`/empty inputs, off-by-one errors, resource leaks (unclosed files/processes/sockets).
   - **Security**: if the code handles user input, file paths, shell commands, HTTP, or secrets, load the bundled `references/owasp_quick_check.md` resource for a quick security checklist.
   - **Error Handling**: avoid bare `except:` swallowing critical failures; verify errors give actionable context.
   - **Maintainability**: clear naming, single responsibility, Python 3.9+ compatibility (`from __future__ import annotations`).
3. **Structured Output Format**:
   Group findings by severity:
   - `[CRITICAL]` — bugs, data loss, or security issues that must be fixed.
   - `[WARNING]` — edge cases, performance issues, or fragile assumptions.
   - `[SUGGESTION]` — readability or small refactoring improvements.

   For every finding, include: exact `file:line`, concise explanation of *why* it matters, and a concrete fix. If no issues are found, explicitly state what was verified.
