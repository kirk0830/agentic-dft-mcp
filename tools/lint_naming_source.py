"""源文件预处理：剥注释与字符串字面量 + 偏移→行列定位（ADR-0028 §2 包化子模块，自 tools/lint_naming.py 搬移）。"""

from __future__ import annotations

import bisect
from pathlib import Path

from lint_naming_model import Comment


# ----------------------------------------------------------------------------------
# 源码预处理：剥注释与字符串（保留偏移与换行），并单独收集注释体供 NOLINT 使用
# ----------------------------------------------------------------------------------


def strip_comments_and_literals(text: str) -> tuple[str, list[Comment]]:
    out = list(text)
    comments: list[Comment] = []
    total = len(text)
    index = 0

    def blank(begin: int, end: int) -> None:
        for pos in range(begin, end):
            if out[pos] != "\n":
                out[pos] = " "

    while index < total:
        char = text[index]
        if char == "/" and index + 1 < total and text[index + 1] == "/":
            end = text.find("\n", index)
            end = total if end < 0 else end
            comments.append(Comment(index, text[index:end]))
            blank(index, end)
            index = end
            continue
        if char == "/" and index + 1 < total and text[index + 1] == "*":
            end = text.find("*/", index + 2)
            end = total if end < 0 else end + 2
            comments.append(Comment(index, text[index:end]))
            blank(index, end)
            index = end
            continue
        if char == '"':
            cursor = index + 1
            while cursor < total and text[cursor] != '"':
                if text[cursor] == "\\":
                    cursor += 1
                cursor += 1
            end = min(cursor + 1, total)
            blank(index, end)
            index = end
            continue
        if char == "'" and not (index > 0 and (text[index - 1].isdigit() or text[index - 1].isalnum())):
            cursor = index + 1
            while cursor < total and text[cursor] != "'":
                if text[cursor] == "\\":
                    cursor += 1
                cursor += 1
            end = min(cursor + 1, total)
            blank(index, end)
            index = end
            continue
        index += 1
    return "".join(out), comments


class SourceFile:
    """一个待检查源文件：保留原文、剥净的代码文本、行号索引。"""

    def __init__(self, path: Path, text: str) -> None:
        self.path = path
        self.text = text
        self.code, self.comments = strip_comments_and_literals(text)
        self._line_starts = [0]
        for position, char in enumerate(text):
            if char == "\n":
                self._line_starts.append(position + 1)

    def line_column(self, offset: int) -> tuple[int, int]:
        line_index = bisect.bisect_right(self._line_starts, offset) - 1
        return line_index + 1, offset - self._line_starts[line_index] + 1

    def locate(self, offset: int) -> tuple[str, int, int]:
        line, column = self.line_column(offset)
        return str(self.path), line, column
