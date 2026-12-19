#!/usr/bin/env python3
# Copyright (c) 2026, Anders Jensen-Waud. BSD 3-Clause License (see LICENSE.inference-skills).
# Copied unchanged from inference-skills, skills/agent-serving-gate/scripts/template_lint.py at 6d5f612.
"""Lint a model's Jinja chat template for faults that break coding agents. Python 3 standard library only.

Reads the template from a model directory (chat_template.jinja, else chat_template.json, else
tokenizer_config.json), from one of those files, or from a bare .jinja file. A tokenizer_config.json whose
"chat_template" is a list of named templates is linted one template at a time.

  template_lint.py $MODEL_DIR
  template_lint.py $MODEL_DIR/tokenizer_config.json --json lint.json
  template_lint.py chat_template.jinja --strict

Checks (FAIL breaks agents, WARN costs speed or context, INFO describes the template):
  time-in-prompt      FAIL  strftime_now with an hour/minute/second format: the prefix changes every turn
  date-in-prompt      WARN  a date in the prompt: the prefix changes daily, and prompt caches miss after midnight
  no-tools-block      FAIL  the template never reads `tools`: offered tools are dropped silently
  no-tool-role        FAIL  no branch for role 'tool' (or 'ipython'): tool results vanish or raise
  tool-calls-dropped  FAIL  the template never reads `tool_calls`: earlier calls vanish from history
  no-generation-prompt WARN the template never reads `add_generation_prompt`: the server must open the reply
  unbalanced-blocks   FAIL  an {% if/for/macro/... %} without its end tag, or a stray end/else
  reasoning-resent    WARN  earlier turns' reasoning is rendered back with no limit: context grows every turn
  reasoning-stripped  INFO  earlier reasoning is cut: history re-renders, so the cache misses from that turn
  effort-in-prompt    WARN  the effort level is written into the prompt: changing it mid-conversation misses the cache
  knobs               INFO  thinking switches the template reads (enable_thinking, reasoning_effort, ...)

Prints one finding per line, then a final line `TEMPLATE_LINT: <PASS|FAIL> ...`.
Exit codes: 0 pass (warnings allowed unless --strict), 1 a FAIL finding (or a WARN with --strict),
2 usage or input error (no template found, unreadable JSON).
"""
import argparse
import json
import os
import re
import sys

OPENERS = {"if", "for", "macro", "call", "filter", "raw", "block", "generation", "with"}
MIDDLES = {"elif": {"if"}, "else": {"if", "for"}}
TAG = re.compile(r"\{%-?\s*(\w+)(.*?)-?%\}", re.S)
TIME_FMT = re.compile(r"%[HIMSpXcTr]")
STRFTIME = re.compile(r"strftime_now\(\s*(['\"])(.*?)\1", re.S)
DATE_VARS = re.compile(r"\b(date_string|current_date|today|datetime|now\(\))")
ROLE_TOOL = re.compile(r"""role['"\]]*\s*(==|!=|in|is)\s*[\[\(]?[^%}]*?['"](tool|ipython)['"]""")
REASONING = re.compile(r"\breasoning_content\b|\.reasoning\b|\[['\"]reasoning['\"]\]|<think>|</think>")
EFFORT_TEXT = re.compile(r"['\"][^'\"\n]*\beffort\b[^'\"\n]*['\"]", re.I)
LIMITERS = re.compile(r"last_query_index|last_user|loop\.last|ns\.last|clear_thinking|"
                      r"split\(\s*['\"]</think>['\"]|preserve_thinking|keep_thinking|loop\.index0\s*>")
KNOBS = ("enable_thinking", "reasoning_effort", "thinking_budget", "clear_thinking", "thinking")


def line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def check_balance(text):
    """Return a list of (line, message) for unbalanced block tags. Comments and raw blocks are skipped."""
    text = re.sub(r"\{#.*?#\}", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    problems, stack = [], []
    for m in TAG.finditer(text):
        word, rest, ln = m.group(1), m.group(2), line_of(text, m.start())
        if stack and stack[-1][0] == "raw" and word != "endraw":
            continue
        if word == "set":
            if "=" not in rest:  # block form: {% set x %}...{% endset %}
                stack.append(("set", ln))
        elif word in OPENERS:
            stack.append((word, ln))
        elif word in MIDDLES:
            if not stack or stack[-1][0] not in MIDDLES[word]:
                problems.append((ln, "{%% %s %%} outside an if/for block" % word))
        elif word.startswith("end"):
            want = word[3:]
            if not stack:
                problems.append((ln, "{%% %s %%} with no open block" % word))
            elif stack[-1][0] != want:
                problems.append((ln, "{%% %s %%} closes {%% %s %%} opened on line %d" % (word, stack[-1][0],
                                                                                        stack[-1][1])))
                stack.pop()
            else:
                stack.pop()
    for word, ln in stack:
        problems.append((ln, "{%% %s %%} never closed" % word))
    for a, b in (("{%", "%}"), ("{#", "#}")):  # not {{ }}: JSON in string literals ends in }}
        if text.count(a) != text.count(b):
            problems.append((0, "%d '%s' but %d '%s'" % (text.count(a), a, text.count(b), b)))
    return problems


def lint(text):
    """Lint one template string. Returns a list of findings: dicts with code, level, line, message."""
    out = []

    def add(code, level, msg, pos=None):
        out.append({"code": code, "level": level, "line": line_of(text, pos) if pos is not None else 0,
                    "message": msg})

    timed = False
    for m in STRFTIME.finditer(text):
        if TIME_FMT.search(m.group(2)):
            timed = True
            add("time-in-prompt", "FAIL", "strftime_now(%r) puts the time in the prompt; every turn gets a new "
                "prefix and the prompt cache never hits" % m.group(2), m.start())
        else:
            add("date-in-prompt", "WARN", "strftime_now(%r) puts the date in the prompt; the prefix changes "
                "daily" % m.group(2), m.start())
    if not timed:
        m = DATE_VARS.search(text)
        if m and not STRFTIME.search(text):
            add("date-in-prompt", "WARN", "reads %r; if the caller fills it each request, the prefix changes"
                % m.group(1), m.start())
    if not re.search(r"\btools\b", text):
        add("no-tools-block", "FAIL", "never reads `tools`; offered tools never reach the model")
    if not ROLE_TOOL.search(text):
        add("no-tool-role", "FAIL", "no branch for role 'tool'; tool results are dropped or raise an error")
    if "tool_calls" not in text:
        add("tool-calls-dropped", "FAIL", "never reads `tool_calls`; earlier calls vanish from the history")
    if "add_generation_prompt" not in text:
        add("no-generation-prompt", "WARN", "never reads `add_generation_prompt`; the server must open the "
            "assistant turn itself, so check one rendered prompt ends in the reply header")
    for ln, msg in check_balance(text):
        out.append({"code": "unbalanced-blocks", "level": "FAIL", "line": ln, "message": msg})
    m = REASONING.search(text)
    if m:
        if LIMITERS.search(text):
            add("reasoning-stripped", "INFO", "earlier turns' reasoning is cut or limited; the history "
                "re-renders, so the prompt cache misses from the first cut turn", m.start())
        else:
            add("reasoning-resent", "WARN", "renders reasoning with no limit to the last turn; every earlier "
                "turn's reasoning is resent and context grows", m.start())
    if "reasoning_effort" in text:
        lines = text.split("\n")
        hits = [m for m in EFFORT_TEXT.finditer(text) if "raise_exception" not in lines[line_of(text, m.start()) - 1]]
        m = hits[0] if hits else None
        if m:
            add("effort-in-prompt", "WARN", "renders the reasoning effort as prompt text (%s); a different effort "
                "on a later turn changes the prefix and the prompt cache misses" % m.group(0)[:60], m.start())
    found = [k for k in KNOBS if re.search(r"\b%s\b" % k, text)]
    if found:
        add("knobs", "INFO", "reads " + ", ".join(found))
    return out


def load_templates(path):
    """Return [(name, template_text)] from a model dir, tokenizer_config.json, chat_template.json or .jinja."""
    if os.path.isdir(path):
        for name in ("chat_template.jinja", "chat_template.json", "tokenizer_config.json"):
            p = os.path.join(path, name)
            if os.path.isfile(p):
                return load_templates(p)
        raise ValueError("no chat_template.jinja, chat_template.json or tokenizer_config.json in %s" % path)
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    if not path.endswith(".json"):
        return [("template", raw)]
    data = json.loads(raw)
    tpl = data.get("chat_template") if isinstance(data, dict) else None
    sibling = os.path.join(os.path.dirname(path), "chat_template.jinja")
    if tpl is None and os.path.isfile(sibling):
        return load_templates(sibling)
    if tpl is None:
        raise ValueError("%s has no chat_template field" % path)
    if isinstance(tpl, str):
        return [("chat_template", tpl)]
    return [(t.get("name", "template%d" % i), t.get("template", "")) for i, t in enumerate(tpl)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="model directory, tokenizer_config.json, chat_template.json or a .jinja file")
    ap.add_argument("--strict", action="store_true", help="treat WARN findings as failures")
    ap.add_argument("--json", help="write findings to this JSON file")
    a = ap.parse_args(argv)
    try:
        templates = load_templates(a.path)
    except (OSError, ValueError) as e:
        print("TEMPLATE_LINT: ERROR %s" % e)
        return 2
    report, fails, warns = {}, 0, 0
    for name, text in templates:
        findings = lint(text)
        report[name] = findings
        for f in findings:
            print("%-5s %-20s %s:%d %s" % (f["level"], f["code"], name, f["line"], f["message"]))
            fails += f["level"] == "FAIL"
            warns += f["level"] == "WARN"
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)
    bad = fails or (a.strict and warns)
    print("TEMPLATE_LINT: %s %d fail, %d warn over %d template(s)" % ("FAIL" if bad else "PASS", fails, warns,
                                                                     len(templates)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
