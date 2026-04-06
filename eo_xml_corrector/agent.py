"""
EO XML Corrector Agent
----------------------
Flow:
  1. Load log_fixes.json (known fix rules) and eo_tag_schema.json (EO custom tags)
  2. Call Ollama once with full context: rules + schema + APJC log + EO XML
  3. LLM identifies all issues and returns the fully corrected XML document
  4. Any new rules suggested by the LLM can be saved back to log_fixes.json
"""

import json
import logging
import re
import sys
import time
from datetime import date
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger("eo_xml_corrector.agent")

from langchain_ollama import ChatOllama

sys.path.insert(0, str(Path(__file__).parent))
from xml_corrector import save_new_rule

KNOWLEDGE_PATH = Path(__file__).parent / "knowledge" / "log_fixes.json"
SCHEMA_PATH    = Path(__file__).parent / "knowledge" / "eo_tag_schema.json"


# ---------------------------------------------------------------------------
# Context loaders
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_fixes_context() -> str:
    with open(KNOWLEDGE_PATH) as f:
        kb = json.load(f)
    lines = ["=== KNOWN FIX RULES (log_fixes.json) ==="]
    for rule in kb["rules"]:
        lines.append(f"\nRule ID: {rule['id']}")
        lines.append(f"  Description: {rule['description']}")
        if rule.get("log_pattern"):
            lines.append(f"  Log pattern: {rule['log_pattern']}")
        if rule.get("log_example"):
            lines.append(f"  Log example: {rule['log_example']}")
        lines.append(f"  Fix: {rule['fix_summary']}")
    return "\n".join(lines)


@lru_cache(maxsize=1)
def _load_schema_context() -> str:
    with open(SCHEMA_PATH) as f:
        schema = json.load(f)
    lines = [
        f"=== EO TAG SCHEMA ({schema['namespace']}) ===",
        f"Root element: <{schema['document_root']}>",
        "",
    ]
    for tag in schema["tags"]:
        req = [a["name"] for a in tag["attributes"] if a.get("required")]
        opt = [a["name"] for a in tag["attributes"] if not a.get("required")]
        parts = []
        if req:
            parts.append("required attrs: " + ", ".join(f"@{a}" for a in req))
        if opt:
            parts.append("optional attrs: " + ", ".join(f"@{a}" for a in opt))
        attr_str = " | " + "; ".join(parts) if parts else ""
        children = ", ".join(f"<{c}>" for c in tag["children"]) if tag["children"] else "none"
        lines.append(f"<{tag['tag']}>{attr_str}")
        lines.append(f"  {tag['description']}")
        lines.append(f"  Children: {children}")
        if tag.get("notes"):
            lines.append(f"  Rules: {tag['notes']}")
    lines += ["", "=== COMMON ERRORS ==="]
    for err in schema.get("common_errors", []):
        lines.append(f"  {err['error']}: {err['description']}")
        lines.append(f"    Fix: {err['fix']}")
    return "\n".join(lines)


def _reload_fixes_context() -> None:
    _load_fixes_context.cache_clear()


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

def _get_llm() -> ChatOllama:
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        import config
        return ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0.1, num_ctx=16384)
    except Exception:
        return ChatOllama(model="mistral", base_url="http://localhost:11434", temperature=0.1, num_ctx=16384)


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _build_prompt(xml_text: str, log_text: str | None) -> str:
    return (
        "You are an expert EO (Engineering Order) XML correction agent for the APJC aviation system.\n\n"
        + _load_schema_context() + "\n\n"
        + _load_fixes_context() + "\n\n"
        "=== APJC SERVER LOG ===\n"
        f"{log_text[-4000:] if log_text else 'Not provided'}\n\n"
        "=== EO XML CONTENT ===\n"
        f"{xml_text}\n\n"
        "Your tasks:\n"
        "1. Analyse the APJC log and EO XML above.\n"
        "2. Identify all errors by referencing the EO TAG SCHEMA and KNOWN FIX RULES.\n"
        "3. Apply the appropriate fix for each error.\n"
        "4. Return the COMPLETE corrected XML document (not just a snippet).\n"
        "5. If you found errors not covered by any known rule, list them as new rules.\n\n"
        "Respond in this exact format:\n\n"
        "DIAGNOSIS:\n"
        "  - [rule-id or 'new'] <issue found and fix applied>\n\n"
        "CORRECTED XML:\n"
        "```xml\n"
        "<full corrected XML document here>\n"
        "```\n\n"
        "NEW RULES (leave blank if none):\n"
        "  - rule_id | description | fix_summary\n"
    )


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------

def _parse_response(llm_output: str) -> dict:
    corrected_xml = None
    xml_match = re.search(r"```xml\s*([\s\S]+?)\s*```", llm_output)
    if xml_match:
        corrected_xml = xml_match.group(1).strip()

    new_rules = []
    in_rules = False
    for line in llm_output.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("NEW RULES"):
            in_rules = True
            continue
        if in_rules and stripped.startswith("-"):
            rule_text = stripped.lstrip("- ").strip()
            if "|" in rule_text:
                new_rules.append(rule_text)

    return {"corrected_xml": corrected_xml, "new_rules": new_rules}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

class EOCorrectorAgent:
    async def run_streaming(self, xml_text: str, log_text: str | None = None, on_token=None) -> dict:
        prompt = _build_prompt(xml_text, log_text)
        logger.info("[agent.run_streaming] START xml=%d chars, log=%s, prompt=%d chars", len(xml_text), f"{len(log_text)} chars" if log_text else "none", len(prompt))
        llm = _get_llm()
        chunks = []
        t0 = time.time()
        try:
            async for chunk in llm.astream(prompt):
                token = chunk.content
                if token:
                    chunks.append(token)
                    if on_token:
                        await on_token(token)
            elapsed = time.time() - t0
            llm_output = "".join(chunks)
            logger.info("[agent.run_streaming] done in %.1fs, %d chars", elapsed, len(llm_output))
            parsed = _parse_response(llm_output)
            logger.info("[agent.run_streaming] parsed: corrected_xml=%s, new_rules=%d", "yes" if parsed["corrected_xml"] else "no", len(parsed["new_rules"]))
            return {
                "answer": llm_output,
                "corrected_xml": parsed["corrected_xml"],
                "new_rules": parsed["new_rules"],
            }
        except Exception as e:
            logger.exception("[agent.run_streaming] FAILED")
            raise

    def save_suggested_rule(self, rule_line: str) -> str:
        """Save an LLM-suggested rule ('rule_id | description | fix_summary') to log_fixes.json."""
        parts = [p.strip() for p in rule_line.split("|")]
        if len(parts) < 3:
            return "Invalid format."
        rule_id = re.sub(r"\s+", "-", parts[0].lower())[:50]
        save_new_rule({
            "id": rule_id,
            "type": "structural",
            "description": parts[1],
            "log_pattern": None,
            "log_example": None,
            "xml_check": parts[1],
            "fix_summary": parts[2],
            "added": date.today().isoformat(),
            "confirmed_by": "llm",
        })
        _reload_fixes_context()
        return f"Rule '{rule_id}' saved to log_fixes.json."
