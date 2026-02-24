Q1: Design Choices — Architecture
• Sharing conversation_history across tickets is not appropriate.
• Each ticket is independent; LLMs do not learn across API calls, so sharing history doesn’t improve classification.
• Correct approach:
Maintain per-ticket conversation history.
For cross-ticket learning, use offline supervised classifiers or embedding similarity search.
Prompt engineering can guide classification without leaking data between tickets.
Verdict: Use isolated history per ticket; cross-ticket learning should be handled externally, not via shared LLM memory.

Q2: Trace the State — Multiple tool_use blocks
• The triage_ticket loop uses next() → only the first tool_use block per LLM response is processed.
• Messages appended:
Assistant message containing the full LLM response (all tool_use blocks)
User message containing tool result for the first tool_use
• Information loss: Yes — additional tool_use blocks in the same response may be ignored.
• Better approach: iterate through all tool_use blocks in the response to ensure no tool results are lost.

Q3: Predict the Failure Mode — _prune_history
_prune_history only keeps the last 10 messages (MAX_HISTORY_MESSAGES).
Problem: LLM API limits are token-based, not message-count-based.

Long tool outputs or assistant messages can exceed the model context limit, causing a hard API rejection (context length exceeded) on messages.create().
Correct approach: prune based on total token count, not just number of messages, using a token estimation function (e.g., tiktoken).


Q4: Runbook retrieval for docking station ticket
• Ticket: "My laptop screen keeps flickering when I connect it to the docking station. Can someone replace the dock?"
• Runbook chunks retrieved: None
• Reason:
RAG pipeline filters chunks by embedding similarity and similarity_threshold.
No runbook chunk embedding is semantically close enough to the ticket text.
Embedding fallback logic only includes chunks above the threshold → nothing returned.
• Implication: user receives no specific runbook instructions; agent may fallback to generic LLM reasoning.


Q5: VPN error 619 — RAG fix evaluation
• Is increasing top_k effective? :x: No, it just retrieves more generic VPN steps without prioritizing the specific 619 fix.
• Actual root cause: the embedding similarity fails to rank the specific 619 runbook high enough; similarity threshold filters it out.
• Better approach:
Metadata / keyword filtering: store error codes or device type in runbook metadata; retrieve exact matches first.
Hybrid retrieval: combine embedding similarity + keyword/metadata boost.
Optionally, guide the LLM via prompts to prioritize error code matches.
Key insight: embeddings alone are insufficient for highly specific issues; structured metadata or hybrid retrieval ensures precise fixes are returned.