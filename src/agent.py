"""Orchestrator for the IT triage agent."""

from config import client, MODEL, MAX_TOKENS, MAX_HISTORY_MESSAGES, TEMPERATURE
from tools import TOOLS, search_runbooks
from prompts import SYSTEM_PROMPT
from parser import parse_triage_response


def _prune_history(history_list):
    """Keep only the most recent messages while preserving API structure.

    The Anthropic Messages API requires:
      1. The first message must be role "user".
      2. Roles must alternate (user / assistant).
      3. Every tool_use block must have a matching tool_result.

    We trim from the front, skipping forward until we land on a valid
    user message that is NOT a bare tool_result (which would be orphaned).
    """
    if len(history_list) <= MAX_HISTORY_MESSAGES:
        return history_list

    cut = len(history_list) - MAX_HISTORY_MESSAGES

    # Walk forward from the cut point to find a safe starting position.
    while cut < len(history_list):
        msg = history_list[cut]
        # Must start with a user message
        if msg["role"] != "user":
            cut += 1
            continue
        # Must not be a tool_result (it would reference an assistant
        # tool_use block we already cut away)
        content = msg.get("content", "")
        if isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        ):
            cut += 1
            continue
        break

    del history_list[:cut]
    return history_list


def triage_ticket(ticket_text, ticket_id):
    """Process a single ticket through the triage loop.

    Each ticket gets its own conversation history so there is no
    cross-ticket context leakage.
    """
    conversation_history = [{"role": "user", "content": ticket_text}]

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        system=SYSTEM_PROMPT,
        tools=TOOLS,
        messages=conversation_history,
    )

    # -------------------------------------------------------------
    # Agent Loop — handle ALL tool_use blocks per turn
    # -------------------------------------------------------------

    while response.stop_reason == "tool_use":
        # Collect every tool_use block the model emitted this turn
        tool_uses = [b for b in response.content if b.type == "tool_use"]

        if not tool_uses:
            break

        # Append the full assistant message (contains all tool_use blocks)
        conversation_history.append(
            {"role": "assistant", "content": response.content}
        )

        # Build a tool_result for each tool_use so none are orphaned
        tool_results = []
        for tu in tool_uses:
            tool_result_text = search_runbooks(tu.input)
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": tool_result_text,
                }
            )

        conversation_history.append(
            {"role": "user", "content": tool_results}
        )

        _prune_history(conversation_history)

        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=conversation_history,
        )

    # -------------------------------------------------------------
    # Final Response Handling
    # -------------------------------------------------------------

    raw_response = response.content[0].text
    conversation_history.append({"role": "assistant", "content": response.content})

    result = parse_triage_response(raw_response)
    result["ticket_id"] = ticket_id

    return result