"""Keeps only document citations that a tool really returned, in one standard form."""

import re

DOC = re.compile(r"\[[^\[\]]+?, p\.\d+\]")
GROUP = re.compile(r"\[([^\[\]]*?\.pdf[^\[\]]*)\](?!\()")
PART = re.compile(r"\s*(.+?\.pdf)\s*,?\s*(?:pp?\.|pages?)\s*([\d\s,\-–]+)")


def check_citations(text, allowed):
    def fix(match):
        if not any(PART.match(part) for part in match[1].split(";")):
            return match[0]
        kept = []
        for part in match[1].split(";"):
            found = PART.match(part)
            if not found:
                continue
            for page in re.findall(r"\d+", found[2]):
                cite = f"[{found[1].strip()}, p.{page}]"
                if cite in allowed:
                    kept.append(cite)
        return "".join(dict.fromkeys(kept))

    return GROUP.sub(fix, text)
