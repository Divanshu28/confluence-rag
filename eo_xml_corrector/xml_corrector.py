"""
EO XML Corrector
----------------
Parses APJC server logs, extracts known error patterns, and applies
deterministic fixes to EO XML files based on a persistent knowledge base.
"""

import json
import re
import copy
from pathlib import Path
from dataclasses import dataclass, field
from lxml import etree

KNOWLEDGE_PATH = Path(__file__).parent / "knowledge" / "log_fixes.json"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class LogIssue:
    rule_id: str
    description: str
    detail: str          # raw matched text or structural location
    fix_summary: str
    type: str            # "log_driven" | "structural"


@dataclass
class CorrectionResult:
    issues_found: list[LogIssue] = field(default_factory=list)
    fixes_applied: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    corrected_xml: str | None = None
    changed: bool = False


# ---------------------------------------------------------------------------
# Knowledge base
# ---------------------------------------------------------------------------

def load_rules() -> list[dict]:
    with open(KNOWLEDGE_PATH) as f:
        return json.load(f)["rules"]


def save_new_rule(rule: dict) -> None:
    """Append a new rule to the knowledge base."""
    with open(KNOWLEDGE_PATH) as f:
        kb = json.load(f)
    kb["rules"].append(rule)
    with open(KNOWLEDGE_PATH, "w") as f:
        json.dump(kb, f, indent=2)


# ---------------------------------------------------------------------------
# Log parser
# ---------------------------------------------------------------------------

def parse_log(log_text: str) -> list[LogIssue]:
    """Scan APJC log text for known error patterns."""
    rules = load_rules()
    issues: list[LogIssue] = []

    for rule in rules:
        if rule["type"] != "log_driven" or not rule.get("log_pattern"):
            continue
        pattern = re.compile(rule["log_pattern"])
        for match in pattern.finditer(log_text):
            issues.append(LogIssue(
                rule_id=rule["id"],
                description=rule["description"],
                detail=match.group(0),
                fix_summary=rule["fix_summary"],
                type="log_driven",
            ))

    return issues


# ---------------------------------------------------------------------------
# XML structural checks + fixers
# ---------------------------------------------------------------------------

def _check_and_fix_spanspec(tree: etree._Element, issues: list[LogIssue], fixes: list[str]) -> bool:
    """
    Rule: spanspec-namest-nameend
    In every tgroup, spanspec/@namest must equal the first colspec/@colname
    and spanspec/@nameend must equal the last colspec/@colname.
    Returns True if any change was made.
    """
    changed = False
    for tgroup in tree.iter("tgroup"):
        colspecs = tgroup.findall("colspec")
        if not colspecs:
            continue
        first_colname = colspecs[0].get("colname")
        last_colname = colspecs[-1].get("colname")

        for spanspec in tgroup.findall("spanspec"):
            current_namest = spanspec.get("namest")
            current_nameend = spanspec.get("nameend")
            spanname = spanspec.get("spanname", "")
            needs_fix = False

            if current_namest != first_colname:
                issues.append(LogIssue(
                    rule_id="spanspec-namest-nameend",
                    description=f'spanspec[@spanname="{spanname}"] namest="{current_namest}" should be "{first_colname}"',
                    detail=f'tgroup cols={tgroup.get("cols")}',
                    fix_summary=f'Changed namest from "{current_namest}" to "{first_colname}"',
                    type="structural",
                ))
                spanspec.set("namest", first_colname)
                needs_fix = True

            if current_nameend != last_colname:
                issues.append(LogIssue(
                    rule_id="spanspec-namest-nameend",
                    description=f'spanspec[@spanname="{spanname}"] nameend="{current_nameend}" should be "{last_colname}"',
                    detail=f'tgroup cols={tgroup.get("cols")}',
                    fix_summary=f'Changed nameend from "{current_nameend}" to "{last_colname}"',
                    type="structural",
                ))
                spanspec.set("nameend", last_colname)
                needs_fix = True

            if needs_fix:
                fixes.append(
                    f'[spanspec-namest-nameend] spanname="{spanname}": '
                    f'namest="{current_namest}"→"{first_colname}", '
                    f'nameend="{current_nameend}"→"{last_colname}"'
                )
                changed = True

    return changed


STRUCTURAL_FIXERS = [
    _check_and_fix_spanspec,
]


# ---------------------------------------------------------------------------
# XML extraction from log
# ---------------------------------------------------------------------------

def extract_xml_from_log(log_text: str) -> str | None:
    """
    APJC logs sometimes embed raw XML inline. Extract the first <?xml ...?> block found.
    Returns the XML string or None if not present.
    """
    match = re.search(r"(<\?xml[\s\S]+?>[\s\S]+?</eo>)", log_text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


# ---------------------------------------------------------------------------
# Core correction entry point
# ---------------------------------------------------------------------------

def correct_xml(xml_text: str, log_text: str | None = None) -> CorrectionResult:
    """
    Given EO XML content and optional APJC log text:
    1. Scan log for known error patterns.
    2. Run all structural fixers on the XML.
    3. Return a CorrectionResult with issues, fixes applied, and corrected XML.
    """
    result = CorrectionResult()

    # Step 1: Log-driven issues
    if log_text:
        result.issues_found.extend(parse_log(log_text))
        for issue in result.issues_found:
            if issue.type == "log_driven":
                result.warnings.append(f"[{issue.rule_id}] {issue.detail} — {issue.fix_summary}")

    # Step 2: Parse XML — strip DOCTYPE to avoid external entity resolution
    xml_clean = re.sub(r"<!DOCTYPE[^[>]*(\[[^\]]*\])?>", "", xml_text, flags=re.DOTALL).strip()

    try:
        parser = etree.XMLParser(recover=True, resolve_entities=False)
        tree = etree.fromstring(xml_clean.encode(), parser)
    except etree.XMLSyntaxError as e:
        result.warnings.append(f"XML parse error (proceeding with recovery): {e}")
        return result

    # Step 3: Apply structural fixers
    original_tree = copy.deepcopy(tree)
    issues_before = len(result.issues_found)
    for fixer in STRUCTURAL_FIXERS:
        changed = fixer(tree, result.issues_found, result.fixes_applied)
        if changed:
            result.changed = True

    # Step 4: Serialize corrected XML
    corrected = etree.tostring(tree, pretty_print=True, encoding="unicode")

    # Re-attach DOCTYPE if it was in the original
    doctype_match = re.search(r"(<!DOCTYPE[\s\S]+?\]>)", xml_text, re.DOTALL)
    if doctype_match:
        corrected = '<?xml version="1.0" encoding="UTF-8"?>\n' + doctype_match.group(1) + "\n" + corrected
    else:
        corrected = '<?xml version="1.0" encoding="UTF-8"?>\n' + corrected

    result.corrected_xml = corrected
    return result
