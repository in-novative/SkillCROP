# -*- coding: utf-8 -*-
"""统一 prompt 模板。修改模板时必须递增 PROMPT_VERSION（进入缓存/日志键）。"""

PROMPT_VERSION = "v2"

ANSWER_TAG = "Answer:"


def _task_body(instance: dict) -> str:
    q = instance["question"]
    if instance["dataset"] == "bigcodebench":
        ev = instance["eval_data"]
        return (f"Task description:\n{q}\n\n"
                f"Function signature to complete (do NOT redefine it):\n"
                f"```python\n{ev['code_prompt']}\n```\n")
    return f"Question:\n{q}\n"


def final_answer_messages(instance: dict, skills_text: str) -> list:
    """最终作答 prompt：五种方法共用，仅 skills_text 来源不同。"""
    ds = instance["dataset"]
    if ds == "bigcodebench":
        system = (
            "You are an expert Python programmer. Complete the given task. "
            "If reference skills are provided, use them as documentation. "
            "Output ONLY the function body completion (no imports, no def line, "
            "no tests, no explanation) inside a single ```python code block."
        )
    else:
        system = (
            "You are an expert assistant. Solve the task carefully. "
            "If reference skills are provided, use them as authoritative documentation. "
            f"End your reply with a final line of the form '{ANSWER_TAG} <final answer>'. "
            "Keep the final answer concise (a number, expression, option, yes/no, "
            "date, name, or short string as the task requires)."
        )
    # 论文协议：skill 全文 prepended 在任务 prompt 之前
    ref = (f"Reference skills:\n\n{skills_text}\n\n" if skills_text else "")
    user = f"{ref}{_task_body(instance)}".strip() + "\n\nNow solve the task."
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def repair_messages(instance: dict, prev_reply: str) -> list:
    """格式修复追问（各方法规则一致，token 计入成本）。"""
    ds = instance["dataset"]
    if ds == "bigcodebench":
        ask = ("Your previous reply did not follow the required format. "
               "Reply again with ONLY the function body completion inside a "
               "single ```python code block.")
    else:
        ask = (f"Your previous reply did not end with the required final line. "
               f"Restate your final answer now as a single line: "
               f"'{ANSWER_TAG} <final answer>'. Output nothing else.")
    return [{"role": "user", "content":
             f"Previous reply:\n{prev_reply}\n\n{ask}"}]


# ---------------- 目录浏览（LLM Selection / Progressive Disclosure） ----------------
def browse_messages(instance: dict, toc: str, page_size: int,
                    history: list, max_select: int, level_hint: str) -> list:
    """目录浏览轮。history 为 [(role, content), ...] 的此前页面往返。"""
    system = (
        "You are a skill librarian. A task is given, and you can browse a "
        "skill catalog to find helpful skills. The catalog is paginated; the "
        "table of contents (TOC) shows skill domains and their page ranges.\n"
        "Protocol (strict):\n"
        "- To view a page, reply exactly: PAGE <number>\n"
        f"- To finish selection, reply exactly: SELECT: <skill_id1>, <skill_id2>, "
        f"... (at most {max_select} ids)\n"
        "- No other output format is accepted.\n"
        + level_hint
    )
    user = (f"{_task_body(instance)}\n\n{toc}\n\n"
            "Which page do you want to view, or which skills do you select? "
            "(reply PAGE <n> or SELECT: ...)")
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": user}]
    msgs.extend(history)
    return msgs


def shortlist_messages(instance: dict, shortlist: list, max_select: int) -> list:
    """Progressive Disclosure 第 2 层：候选的名称+描述 → 缩小选择。"""
    lines = [f"{sk['skill_id']} | {sk['name']} | "
             f"{' '.join(sk['description'].split())[:300]}"
             for sk in shortlist]
    system = (
        "You are a skill librarian. Below are candidate skills (name + "
        "description) for the given task. Choose the most helpful ones.\n"
        f"Reply exactly: SELECT: <skill_id1>, ... (at most {max_select} ids)."
    )
    user = (f"{_task_body(instance)}\n\nCandidates:\n" +
            "\n".join(lines) + "\n\nWhich skills do you select?")
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


# ---------------- 判官 LLM ----------------
def judge_messages(question: str, gold_answer: str, pred_answer: str,
                   dataset: str, answer_type: str) -> list:
    system = (
        "You are a strict grader. Decide whether the predicted answer is "
        "equivalent to the gold answer for the given question. "
        "Equivalent means the same value/option/bool/date/entity, allowing "
        "formatting differences (units, spacing, LaTeX, percent vs fraction "
        "with same value, 'true' vs 'yes'). If either answer is meaningless, "
        "not an answer, or the values differ, it is NOT equivalent.\n"
        "Reply with exactly one line: VERDICT: yes  or  VERDICT: no"
    )
    user = (f"Dataset: {dataset}\n"
            f"Answer type: {answer_type or 'unknown'}\n\n"
            f"Question:\n{question}\n\n"
            f"Gold answer: {gold_answer}\n"
            f"Predicted answer: {pred_answer}\n\n"
            "Is the predicted answer equivalent to the gold answer?")
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]
