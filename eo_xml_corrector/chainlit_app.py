"""
Chainlit UI for the EO XML Corrector Agent.

Usage:
  cd eo_xml_corrector
  chainlit run chainlit_app.py
"""

import asyncio
import logging
import re
import time
from datetime import date
import chainlit as cl

logger = logging.getLogger("eo_xml_corrector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

from xml_corrector import load_rules, save_new_rule, extract_xml_from_log
from agent import EOCorrectorAgent

LOG_KEY    = "log_text"
XML_KEY    = "xml_text"
RESULT_KEY = "last_result"
AGENT_KEY  = "agent"


def _read_upload(file: cl.File) -> str:
    with open(file.path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


@cl.on_chat_start
async def on_start():
    cl.user_session.set(LOG_KEY, None)
    cl.user_session.set(XML_KEY, None)
    cl.user_session.set(RESULT_KEY, None)
    cl.user_session.set(AGENT_KEY, EOCorrectorAgent())

    rules = load_rules()
    await cl.Message(
        content=(
            "## EO XML Corrector\n\n"
            f"Knowledge base: **{len(rules)} fix rules** in `log_fixes.json`\n\n"
            "**Workflow:**\n"
            "1. Attach your **APJC log file** (`.log` or `.txt`)\n"
            "2. Attach your **EO XML file** (`.xml`) — or it is extracted from the log automatically\n"
            "3. Type **`fix`** — Ollama analyses the log + XML using the known rules and EO tag schema\n"
            "4. Type **`save rules`** to add any new rules the LLM suggested to `log_fixes.json`\n"
            "5. Type **`download`** to get the corrected XML\n\n"
            "**Other commands:** `rules` · `learn: <desc> | <fix>`"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    text = message.content.strip().lower()
    logger.info("[on_message] received: %r, elements: %d", text, len(message.elements) if message.elements else 0)

    # ── File uploads ──────────────────────────────────────────────────────
    if message.elements:
        for elem in message.elements:
            if not isinstance(elem, cl.File):
                continue
            name = elem.name.lower()
            content = _read_upload(elem)

            if name.endswith(".xml"):
                cl.user_session.set(XML_KEY, content)
                await cl.Message(content=f"XML file `{elem.name}` loaded ({len(content):,} chars).").send()

            elif name.endswith((".log", ".txt")):
                cl.user_session.set(LOG_KEY, content)
                embedded = extract_xml_from_log(content)
                if embedded and not cl.user_session.get(XML_KEY):
                    cl.user_session.set(XML_KEY, embedded)
                    await cl.Message(
                        content=f"Log file `{elem.name}` loaded. **Embedded XML extracted automatically.**"
                    ).send()
                else:
                    await cl.Message(content=f"Log file `{elem.name}` loaded ({len(content):,} chars).").send()
            else:
                await cl.Message(
                    content=f"Unrecognised file type `{elem.name}`. Please upload `.xml` or `.log/.txt`."
                ).send()
        if not text:
            return

    # ── fix ───────────────────────────────────────────────────────────────
    if text == "fix":
        xml_text = cl.user_session.get(XML_KEY)
        log_text = cl.user_session.get(LOG_KEY)
        agent: EOCorrectorAgent = cl.user_session.get(AGENT_KEY)

        if not xml_text:
            await cl.Message(
                content="No XML loaded. Please attach an EO XML file (or a log file containing embedded XML)."
            ).send()
            return

        logger.info("[fix] XML loaded (%d chars), log loaded (%s)", len(xml_text), f"{len(log_text)} chars" if log_text else "none")
        await cl.Message(content="Sending to Ollama — this may take a moment...").send()

        msg = cl.Message(content="")
        await msg.send()

        try:
            logger.info("[fix] calling Ollama (streaming)...")
            result = await agent.run_streaming(
                xml_text=xml_text,
                log_text=log_text,
                on_token=lambda token: msg.stream_token(token),
            )
            await msg.update()
            logger.info("[fix] streaming complete, answer length: %d", len(result.get("answer", "")))
            cl.user_session.set(RESULT_KEY, result)
        except Exception as e:
            logger.exception("[fix] Ollama call failed")
            await cl.Message(content=f"**Error calling Ollama:** `{e}`").send()
            return

        if result.get("corrected_xml"):
            await cl.Message(content="Type **`download`** to get the corrected XML.").send()

        if result.get("new_rules"):
            rules_text = "\n".join(f"  - `{r}`" for r in result["new_rules"])
            await cl.Message(
                content=(
                    "**LLM suggested new rules for the knowledge base:**\n"
                    + rules_text
                    + "\n\nType **`save rules`** to add them to `log_fixes.json`."
                )
            ).send()
        return

    # ── download ──────────────────────────────────────────────────────────
    if text == "download":
        result = cl.user_session.get(RESULT_KEY)
        if not result or not result.get("corrected_xml"):
            await cl.Message(content="No corrected XML available. Run `fix` first.").send()
            return

        output_path = "/tmp/eo_corrected.xml"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result["corrected_xml"])

        await cl.Message(
            content="Corrected XML ready:",
            elements=[cl.File(name="eo_corrected.xml", path=output_path, display="inline")],
        ).send()
        return

    # ── save rules ────────────────────────────────────────────────────────
    if text == "save rules":
        result = cl.user_session.get(RESULT_KEY)
        agent: EOCorrectorAgent = cl.user_session.get(AGENT_KEY)
        if not result or not result.get("new_rules"):
            await cl.Message(content="No pending rule suggestions. Run `fix` first.").send()
            return
        saved = [agent.save_suggested_rule(r) for r in result["new_rules"]]
        await cl.Message(content="\n".join(saved)).send()
        return

    # ── rules ─────────────────────────────────────────────────────────────
    if text == "rules":
        rules = load_rules()
        lines = [f"### Known Fix Rules ({len(rules)} total)\n"]
        for r in rules:
            lines.append(f"**{r['id']}** (`{r['type']}`)")
            lines.append(f"  {r['description']}")
            lines.append(f"  _Fix:_ {r['fix_summary']}\n")
        await cl.Message(content="\n".join(lines)).send()
        return

    # ── learn ─────────────────────────────────────────────────────────────
    if message.content.strip().lower().startswith("learn:"):
        payload = message.content[len("learn:"):].strip()
        if "|" not in payload:
            await cl.Message(content="Format: `learn: <error description> | <fix description>`").send()
            return
        desc, fix = [p.strip() for p in payload.split("|", 1)]
        rule_id = re.sub(r"\s+", "-", desc.lower())[:40]
        save_new_rule({
            "id": rule_id,
            "type": "structural",
            "description": desc,
            "log_pattern": None,
            "log_example": None,
            "xml_check": desc,
            "fix_summary": fix,
            "added": date.today().isoformat(),
            "confirmed_by": "user",
        })
        await cl.Message(content=f"Rule `{rule_id}` saved to `log_fixes.json`.").send()
        return

    # ── fallback ──────────────────────────────────────────────────────────
    await cl.Message(
        content="Commands: **`fix`** · **`download`** · **`save rules`** · **`rules`** · **`learn: <desc> | <fix>`**\n"
                "Or attach a `.log` / `.xml` file."
    ).send()
