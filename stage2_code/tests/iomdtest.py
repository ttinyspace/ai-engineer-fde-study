import re

def fix_cross_page_table(md_text: str) -> str:
    lines = md_text.splitlines()
    out = []
    # 匹配形如 "|  |  | 跨页延续的说明文字 |" 的 Markdown 表格行
    cont_row = re.compile(r"^\|\s*\|\s*\|(.+)\|\s*$")

    for line in lines:
        m = cont_row.match(line.strip())
        if m and out and out[-1].strip().startswith("|"):
            prev = out[-1].rstrip()
            if prev.endswith("|"):
                prev = prev[:-1].rstrip()
            out[-1] = f"{prev}{m.group(1).strip()} |"
        else:
            out.append(line)
    return "\n".join(out)

# 用法示例
with open("input.md", "r", encoding="utf-8") as f:
    fixed = fix_cross_page_table(f.read())

with open("output_fixed.md", "w", encoding="utf-8") as f:
    f.write(fixed)