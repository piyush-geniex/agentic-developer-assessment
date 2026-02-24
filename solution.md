# Solution

## Q1: Design Choices — Architecture

This is a bad design choice. The comment in `main.py` says history is shared "so the model can learn classification patterns," but that's not how LLMs work. The model doesn't retain anything between API calls — it's stateless. What's actually happening is that old tickets and their runbook results just pile up in context, acting like implicit few-shot examples the model never asked for.

Several things go wrong with this:

- **Non-determinism.** The output becomes order-dependent. If you run TKT-003 before TKT-001 instead of after, you could get a different classification because the prior context changed. Triage should be deterministic — same ticket in, same result out.
- **Cross-contamination.** VPN troubleshooting content from TKT-001 is sitting right there in context when the model classifies TKT-002 (a Salesforce access request). The model might pick up the wrong runbook context and let it bleed into the classification.
- **Wasted context budget.** Each ticket adds roughly 4 messages to history (ticket text, tool call, tool result, final answer). That's context window being spent on old conversations instead of the _current_ ticket's retrieval and reasoning.
- **Accelerated fragility.** The faster the shared history grows, the sooner `_prune_history` kicks in and starts chopping, which introduces its own structural failures (see Q3).

The fix is straightforward — reset `conversation_history = []` before each ticket. Each triage is self-contained and independent. If you genuinely need cross-ticket awareness (like duplicate detection), build an explicit deduplication step rather than relying on implicit conversation leakage.

**Fix applied:** Moved `conversation_history` creation inside `triage_ticket()` so each ticket starts clean.

## Q2: Trace the State

Look at this line in the agent loop:

```python
tool_use = next(b for b in response.content if b.type == "tool_use")
```

`next()` stops at the first match. If the model emits two `tool_use` blocks in one response, only the first gets processed. The second is silently ignored.

But the code still appends the _entire_ `response.content` (containing both blocks) as the assistant message:

```
{"role": "assistant", "content": [ToolUseBlock_1, ToolUseBlock_2]}
```

Then it appends a single `tool_result` referencing only the first block's ID:

```
{"role": "user", "content": [{"type": "tool_result", "tool_use_id": ToolUseBlock_1.id, ...}]}
```

So the history now has an assistant message claiming it wants to call two tools, but we only gave it a result for one. The Anthropic API requires every `tool_use` to have a matching `tool_result`. When the next `messages.create()` fires, it'll 400 because `ToolUseBlock_2` has no corresponding result.

You lose information (second tool never runs) AND you crash the loop. Both bad.

**Fix applied:** Replaced the `next()` call with a list comprehension that collects all `tool_use` blocks, executes each one, and returns all results in a single user message.

## Q3: Predict the Failure Mode

`_prune_history` does `del history_list[:-10]`, keeping the last 10 messages. It's treating the conversation as a flat list when it's actually a structured sequence with rules.

A single tool-use round trip looks like this:

```
user (ticket) → assistant (tool_use id=X) → user (tool_result for X) → assistant (answer)
```

That's 4 messages forming a logical unit. The Anthropic API enforces structure:

1. First message must be `role: "user"`
2. Roles must alternate (`user`, `assistant`, `user`, `assistant`...)
3. Every `tool_result` needs a matching `tool_use` in the preceding assistant message

`del history_list[:-10]` doesn't know about any of this. It just chops from the front. Several failure modes:

- **Cut lands between a `tool_use` and its `tool_result`.** The history now has an orphaned `tool_result` referencing a `tool_use_id` that got pruned. API rejects it.
- **Cut leaves an assistant message at index 0.** First message isn't `role: "user"`. Rejected.
- **Cut creates two consecutive same-role messages.** Role alternation breaks. Rejected.

The right approach is to prune whole conversational exchanges, not individual messages — keep tool_use/tool_result pairs together, always start on a user message, and maintain proper role alternation.

**Fix applied:** Replaced with a role-aware pruner that walks forward from the cut point to find a safe starting position (a regular user message, not a tool_result), so the surviving history always has valid structure.

## Q4: What Happens with THIS Input?

Ticket: _"My laptop screen keeps flickering when I connect it to the docking station. Can someone replace the dock?"_

Note: the ticket text doesn't go straight to `retrieval.py`. The LLM first constructs a query string for the `search_runbooks` tool. But regardless of how the model phrases it ("screen flickering docking station", "laptop display dock issue", etc.), the result is the same. Let me trace through.

**Step 1 — `embed_query()`** checks the three pre-computed embeddings: `"vpn connection error"`, `"salesforce access"`, `"excel crash add-in"`. None match anything about flickering screens.

**Step 2 — Fallback kicks in.** It looks for the literal words `"network"`, `"software"`, `"hardware"`, `"access"` in the query. This is clearly a hardware problem to any human, but the actual word "hardware" doesn't appear anywhere. "Laptop", "screen", "docking station" — none of these are the magic keywords.

No keywords match, so we get the uniform base vector: `[0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]`.

**Step 3 — Cosine similarity** between this uniform vector and each chunk:

| Chunk     | Score |
| --------- | ----- |
| net-001-a | ~0.61 |
| net-001-b | ~0.62 |
| net-002   | ~0.62 |
| sw-001    | ~0.60 |
| sw-002    | ~0.62 |
| hw-001    | ~0.58 |
| acc-001   | ~0.56 |
| acc-002   | ~0.58 |

The `SIMILARITY_THRESHOLD` is 0.85. None come close.

**Chunk IDs returned: None.**

`format_results` gets an empty list and returns `"No matching runbook found. Escalate to L2 support."`

Here's the ironic part: `hw-001` (the hardware diagnostics chunk — the one that's actually relevant) scores _second-to-last_. The more category-polarized a chunk's embedding is, the worse it scores against a uniform vector. So the fallback logic actively pushes you _away_ from the correct answer. It's useless for any query that doesn't literally contain a category name.

**Fix applied:** Expanded the keyword fallback with domain synonyms (`"screen" → hardware`, `"dock" → hardware`, `"vpn" → network`, etc.) and lowered the threshold to 0.55 as a safety net.

## Q5: Fix Evaluation

**Is increasing `top_k` from 3 to 10 effective?** No. It doesn't fix anything.

Look at how `retrieve_chunks` works:

```python
if score >= similarity_threshold:
    scored.append((chunk, score))
scored.sort(key=lambda x: x[1], reverse=True)
return scored[:top_k]
```

The 0.85 threshold filters chunks _before_ the top_k cutoff. If nothing passes the threshold, `scored` is empty. Doesn't matter if top_k is 3 or 3000.

**The actual root cause** is that the entire embedding/retrieval pipeline is fragile. Let me trace through the scenarios for TKT-001 ("error code 619"):

**Scenario A — Exact substring match.** If the LLM phrases its query so that `"vpn connection error"` appears as a substring, we hit the pre-computed embedding. All three network chunks score >0.99 and come back. `net-001-b` (with the 619 fix) actually ranks highest at ~0.9998. But `net-002` (DNS stuff — totally irrelevant) also sneaks in at ~0.9994 because the pre-computed embeddings for network chunks are so similar. All 3 top_k slots fill with network chunks, one of which is noise. The 619 info is there, but diluted.

**Scenario B — Category keyword match.** If the query contains `"network"` but doesn't substring-match the pre-computed key, the fallback produces a network-weighted embedding. Now the ranking shifts: `net-002` (DNS) scores highest at ~0.945, then `net-001-b` (619 fix) at ~0.944, then `net-001-a` (generic VPN) at ~0.936. The 619 content is present but ranked _below_ irrelevant DNS content. The model sees DNS steps first and might latch onto the wrong thing.

**Scenario C — No match at all.** If the query is something like `"error code 619 troubleshooting"` with no pre-computed match and no category keyword, we get the uniform vector. Everything scores ~0.6. Nothing passes the 0.85 threshold. Model gets zero retrieval context and has to guess.

So the real root cause isn't the top_k value. It's that `embed_query` is a hardcoded lookup table with 3 entries and a keyword fallback that barely works. One small rephrasing and you go from "perfect retrieval" to "nothing found."

**What would actually fix this:**

1. **Use a real embedding model** (even something small like `text-embedding-3-small`) so queries get embedded by meaning, not string matching. "Error 619" would naturally land near the chunk about "Error 619: port 1723 is blocked."
2. **Lower the threshold** to ~0.5–0.6, or drop it entirely and let top_k do the filtering. 0.85 is way too aggressive for this kind of embedding quality.
3. **Add keyword search alongside vector search.** A simple substring check for "619" in chunk content would catch this immediately. BM25 would be the more general version — hybrid retrieval (vector + keyword) is standard practice for exactly this reason.
4. **Rethink the chunking.** The 619 fix lives in `net-001-b`, separate from the general VPN steps in `net-001-a`. If chunks had more overlap or kept error codes with their parent section, you wouldn't need two separate retrieval hits to get the full picture.

**Fixes applied:** Lowered threshold to 0.55, expanded keyword synonyms in the fallback, added JSON-based structured output parsing as primary with regex fallback.
