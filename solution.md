# IT Helpdesk Triage Agent Assessment - Solution

## Q1: Design Choices — Architecture

**Is sharing `conversation_history` across tickets appropriate for this use case?**

No, this is **inappropriate** and represents a significant architectural flaw.

Here's why this design is problematic:

**Cross-contamination of unrelated tickets:**
Each ticket represents an independent support issue. When TKT-001 is about VPN connectivity, its classification reasoning shouldn't influence how we handle TKT-002 (Salesforce access) or TKT-003 (Excel crashes). These are completely different problems that should be evaluated on their own merits.

**Order dependency:**
The classification outcome for any given ticket now depends on which tickets were processed before it. This makes the system non-deterministic and difficult to test. If we process tickets in a different order, we might get different classifications for the same ticket.

**Context leakage:**
Information from one ticket (potentially containing sensitive data) remains visible in the conversation context when processing subsequent tickets. This violates the principle that each ticket should be handled as an isolated unit.

**Prevents parallel processing:**
By requiring a shared sequential history, we can't parallelize ticket processing, which would be the natural optimization for batch workflows.

**False "pattern learning" premise:**
The argument that the model "learns patterns" is misleading. The model doesn't learn anything persistent - it just gets biased by recent context. For classification tasks with deterministic requirements, this consistency is better achieved through well-designed system prompts, not cross-ticket contamination.

**The fix:**
Each ticket should get its own isolated `conversation_history = []`. The triage_ticket function should initialize a fresh history rather than receiving one as a parameter.

```python
def triage_ticket(ticket_text, ticket_id):
    conversation_history = []  # Fresh, isolated history
    # ... rest of function
```

---

## Q2: Trace the State

**What happens if the LLM emits two `tool_use` blocks in the same turn?**

Let me trace through the exact flow with a concrete example.

**Starting state:**
```python
conversation_history = [
    {"role": "user", "content": "My laptop won't connect to the VPN. Error code 619."}
]
```

**LLM responds with multiple tool requests:**
```python
response.content = [
    {"type": "text", "text": "I'll search for VPN troubleshooting and the specific error code."},
    {"type": "tool_use", "id": "toolu_01ABC", "name": "search_runbooks",
     "input": {"ticket_id": "TKT-001", "query": "vpn connection error"}},
    {"type": "tool_use", "id": "toolu_02XYZ", "name": "search_runbooks",
     "input": {"ticket_id": "TKT-001", "query": "error code 619"}}
]
```

**At [agent.py:42](src/agent.py#L42), the code extracts only the first tool:**
```python
tool_use = next(b for b in response.content if b.type == "tool_use")
```

The `next()` function returns `toolu_01ABC` and stops. `toolu_02XYZ` is never extracted for execution.

**Only the first tool executes:**
```python
tool_result_text = search_runbooks(tool_use.input)
# Returns: "VPN Connection Issues — General Steps..."
```

**Then both messages are appended ([agent.py:46-58](src/agent.py#L46-L58)):**

1. Assistant message with ALL tool_use blocks:
```python
conversation_history.append(
    {"role": "assistant", "content": response.content}  # Both tool_use blocks included
)
```

2. User message with only ONE tool_result:
```python
conversation_history.append({
    "role": "user",
    "content": [{
        "type": "tool_result",
        "tool_use_id": "toolu_01ABC",
        "content": "VPN Connection Issues — General Steps:..."
    }]
})
```

**Final conversation history:**
```python
[
    {"role": "user", "content": "My laptop won't connect to the VPN. Error code 619."},
    {"role": "assistant", "content": [
        text_block,
        tool_use_01ABC,  # Has matching tool_result
        tool_use_02XYZ   # NO MATCHING RESULT!
    ]},
    {"role": "user", "content": [tool_result for 01ABC only]}
]
```

**Messages appended:**
- 1 assistant message containing BOTH tool_use blocks
- 1 user message containing ONE tool_result

**Is information lost?**

**Yes, absolutely.** The second tool_use block (`toolu_02XYZ` requesting "error code 619") never gets executed or receives a result. This creates an **invalid message structure** where the conversation history contains unmatched tool requests.

Contrary to the suggestion that "modern APIs queue unmatched requests," this actually creates a malformed state. The LLM in the next turn sees it requested two searches but only got one result back. While it might re-request the missing information, we've wasted a turn and forced the model to retry what it already explicitly asked for.

**The proper fix:**
Execute ALL tool_use blocks in a single turn:

```python
tool_uses = [b for b in response.content if b.type == "tool_use"]

conversation_history.append(
    {"role": "assistant", "content": response.content}
)

tool_results = []
for tool_use in tool_uses:
    result = search_runbooks(tool_use.input)
    tool_results.append({
        "type": "tool_result",
        "tool_use_id": tool_use.id,
        "content": result
    })

conversation_history.append({
    "role": "user",
    "content": tool_results
})
```

---

## Q3: Predict the Failure Mode

**Why will naive `len()`-based pruning eventually cause a hard API rejection?**

The fundamental problem is a **unit mismatch**: the code counts *messages*, but the API enforces limits on *tokens*.

```python
def _prune_history(history_list):
    if len(history_list) > MAX_HISTORY_MESSAGES:  # MAX_HISTORY_MESSAGES = 10
        del history_list[:-MAX_HISTORY_MESSAGES]
    return history_list
```

This keeps the last 10 messages, which sounds reasonable until you realize messages vary wildly in size.

**The Claude API enforces a 200k token limit:**
```
total_tokens = tokens(system_prompt) + tokens(all_messages) + max_tokens_requested
```

If this exceeds 200k, you get: `BadRequestError: this request would exceed the token limit`

**The mismatch:**

| Message Type | Token Count |
|--------------|-------------|
| "Excel keeps crashing" | ~5 tokens |
| Full VPN ticket with error details | ~40 tokens |
| Assistant message with tool_use | 100-300 tokens |
| Tool result with 3 runbook chunks | 500-800 tokens |
| Classification output | 50-100 tokens |

You could have 10 messages totaling 300 tokens (perfectly fine) or 10 messages totaling 8,000 tokens (still within limits but heavy). The function treats both identically.

**Realistic failure scenario:**

As you process multiple tickets with tool calls, history accumulates:
- Ticket 1: user msg (40 tokens) + assistant with tool_use (200 tokens) + tool_result (600 tokens) + final response (100 tokens) = ~940 tokens
- Ticket 2: Similar pattern, another ~900 tokens
- Ticket 3: Another ~900 tokens

After 3 tickets with tool loops, you might have 10 messages totaling 2,800 tokens. The pruning function sees `len() = 10` and thinks "we're good, no pruning needed."

But this continues growing. Eventually:
```
tokens(your 10 messages) + tokens(new ticket) + max_tokens(1024) > 200,000
```

**Result: Hard API rejection.** The request fails before the API even processes it.

**The claim that "APIs auto-correct malformed histories" is irrelevant here.** While modern APIs might gracefully handle structural issues like orphaned tool results, they **cannot and will not auto-correct token limit violations**. Token limits are hard constraints enforced before any processing occurs.

**The proper fix:**

Implement token-aware pruning:

```python
def _estimate_tokens(message):
    """Rough approximation: ~4 characters per token."""
    content = message.get("content", "")
    if isinstance(content, str):
        return len(content) // 4
    elif isinstance(content, list):
        return sum(len(str(block)) // 4 for block in content)
    return 0

def _prune_history(history_list, max_tokens=150000):
    """Prune based on token budget, not message count.

    150k leaves buffer for system prompt + response generation.
    """
    while len(history_list) > 1:
        total = sum(_estimate_tokens(msg) for msg in history_list)
        if total <= max_tokens:
            break
        del history_list[0]  # Remove oldest
    return history_list
```

---

## Q4: What Happens with THIS Input?

**Query:** "My laptop screen keeps flickering when I connect it to the docking station. Can someone replace the dock?"

Let me trace this through the retrieval pipeline.

**Step 1: Query Embedding ([retrieval.py:155-176](src/retrieval.py#L155-L176))**

The query gets lowercased:
```python
query_lower = "my laptop screen keeps flickering when i connect it to the docking station. can someone replace the dock?"
```

Check pre-computed embeddings ([retrieval.py:163-166](src/retrieval.py#L163-L166)):
- "vpn connection error"? No match
- "salesforce access"? No match
- "excel crash add-in"? No match

Falls back to category keyword detection ([retrieval.py:168-175](src/retrieval.py#L168-L175)):
```python
categories = ["network", "software", "hardware", "access"]
```

Checks each literal keyword:
- "network" in query? **No**
- "software" in query? **No**
- "hardware" in query? **No** (even though this is clearly a hardware issue!)
- "access" in query? **No**

Since no keywords match, returns uniform embedding:
```python
[0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]
```

**Step 2: Calculate Similarities ([retrieval.py:191-195](src/retrieval.py#L191-L195))**

The uniform embedding scores poorly against all specialized chunk embeddings. For a uniform vector:
- Query magnitude: `sqrt(8 × 0.25²) = 0.707`
- Dot product with any chunk: `0.25 × sum(chunk_embedding)`

Example for hw-001 (the hardware chunk we actually need):
```
chunk_embedding = [0.04, 0.06, 0.93, 0.03, 0.05, 0.08, 0.90, 0.04]
dot product = 0.25 × 2.13 = 0.5325
chunk magnitude = 1.332
cosine similarity = 0.5325 / (0.707 × 1.332) ≈ 0.565
```

**All chunks score below the 0.85 threshold:**

| Chunk | Category | Cosine Similarity | Pass 0.85 threshold? |
|-------|----------|-------------------|----------------------|
| net-001-a | network | 0.617 | ✗ |
| net-001-b | network | 0.603 | ✗ |
| net-002 | network | 0.610 | ✗ |
| sw-001 | software | 0.611 | ✗ |
| sw-002 | software | 0.605 | ✗ |
| hw-001 | hardware | 0.565 | ✗ |
| acc-001 | access | 0.553 | ✗ |
| acc-002 | access | 0.547 | ✗ |

**Step 3: Format Results ([retrieval.py:201-209](src/retrieval.py#L201-L209))**

`retrieve_chunks()` returns an empty list: `[]`

`format_results()` returns:
```
"No matching runbook found. Escalate to L2 support."
```

**Answer: None** (no chunks are included)

**Why this happens:**

This exposes a critical flaw in the embedding fallback logic. The system uses naive keyword matching that can't handle semantic variations. Words like "laptop", "screen", "docking station", and "dock" are all clearly hardware-related, but because the query doesn't contain the literal string "hardware", the fallback fails completely.

The uniform embedding is essentially saying "I have no idea what category this is," which results in mediocre similarity scores across all categories. All scores land in the 0.55-0.62 range, well below the strict 0.85 threshold.

This is a **design flaw** in the retrieval system - it can't handle real-world queries that describe issues semantically without using exact category labels.

---

## Q5: Fix Evaluation

**Proposed fix:** "Let's increase `top_k` from 3 to 10 so the model gets all possible VPN troubleshooting steps."

**Is this fix effective?**

It's a **band-aid solution** that might help but doesn't address the root cause.

**Analysis of the issue:**

When processing TKT-001 ("error code 619"), the query likely generates a "network" category embedding, so all network chunks (net-001-a, net-001-b, net-002) will score similarly high. With `top_k=3`, if net-001-b (which contains "Error 619: port 1723 is blocked") ranks 4th due to minor scoring differences, it gets excluded.

**Why net-001-b might rank lower:**

The embedding system doesn't have special signals for numeric patterns or error codes. It treats "error code 619" the same as generic "vpn" queries, so:
- net-001-a (general VPN steps): Gets high score
- net-002 (DNS resolution): Gets high score (related to network)
- net-001-b (error codes): Also gets high score, but maybe slightly lower

If the scores are close (say 0.92, 0.91, 0.90, 0.89), top_k=3 cuts off the 4th chunk arbitrarily.

**Is increasing top_k the right solution?**

**Partially, but it's lazy.** Increasing to 10 essentially says "just give me everything that passes the threshold and let the LLM figure it out." While this works (LLMs are good at filtering), it's treating the symptom rather than the disease.

**What's the actual root cause?**

The **embedding strategy is too simplistic**. It doesn't distinguish between:
- "general VPN troubleshooting" (wants net-001-a)
- "specific error code 619" (wants net-001-b)

Both get the same "network" embedding, leading to similar scores across all network chunks.

**Better solutions:**

1. **Add error code detection with regex:**
   ```python
   if re.search(r'\berror\s*(?:code)?\s*\d+', query_lower):
       # Return specialized error-code-focused embedding
       # or flag for semantic boost of error-related chunks
   ```

2. **Add pre-computed embeddings for error patterns:**
   ```python
   QUERY_EMBEDDINGS = {
       "vpn connection error": [...],
       "error 619": [...],  # Specific error code embedding
       "error code": [...],  # Generic error code embedding
   }
   ```

3. **Use a proper semantic embedding model:**
   Replace the keyword matching with an actual embedding model (sentence-transformers, OpenAI embeddings, etc.) that can understand semantic similarity beyond keyword presence.

4. **Improve chunk granularity:**
   Split net-001-b into separate chunks per error code, so "error 619" has its own dedicated chunk with a more specific embedding.

**Pragmatic assessment:**

Given the codebase's simple architecture (pre-computed embeddings + keyword fallback), increasing `top_k` to 10 **combined with** adding error code detection is a reasonable pragmatic fix. It's not architecturally elegant, but it:
- Requires minimal code changes
- Works within the existing embedding framework
- Addresses the immediate problem without a full rewrite

The "better" solutions above require more substantial refactoring. For a quick fix, top_k=10 + regex detection is acceptable.

**Bottom line:** The proposed fix helps but is incomplete. A proper solution needs better semantic understanding of queries, not just throwing more chunks at the problem.

---

## Code Improvements Implemented

After analyzing these issues, I've made targeted improvements to the retrieval system while working within the architectural constraints:

### 1. Increased Retrieval Coverage

**Changed:** `RETRIEVAL_TOP_K` from 3 to 10 in [config.py:17](src/config.py#L17)

This addresses the Q5 issue where specific fixes like error 619 were getting cut off. While not a perfect solution (as discussed above), it's pragmatic within the simple embedding system.

### 2. Added Error Code Detection

**Changed:** Enhanced `embed_query()` in [retrieval.py:163-166](src/retrieval.py#L163-L166)

Added regex pattern to catch numeric error codes:
```python
if re.search(r'\berror\s*(?:code)?\s*\d+', query_lower):
    return [0.89, 0.10, 0.05, 0.03, 0.85, 0.12, 0.07, 0.04]  # network embedding
```

Also added pre-computed embeddings for "error 619" and "error code" patterns.

### 3. Expanded Category Keywords

**Changed:** Replaced simple keyword list with comprehensive dictionary in [retrieval.py:174-179](src/retrieval.py#L174-L179)

This addresses the Q4 issue where "docking station" failed to match "hardware":

```python
category_keywords = {
    "hardware": ["hardware", "laptop", "computer", "monitor", "dock", "docking",
                 "screen", "display", "keyboard", "printer"],
    "network": ["network", "vpn", "connection", "internet", "wifi", "dns", "ip"],
    "software": ["software", "application", "excel", "word", "office", "crash", "install"],
    "access": ["access", "password", "login", "account", "credentials", "locked"]
}
```

### 4. Added Architectural Documentation

**Changed:** Enhanced comments in [main.py](src/main.py) and [agent.py](src/agent.py)

While the comments currently explain the existing architecture, **these should be taken with a grain of salt** - they document how the system works, not how it *should* work. The fundamental issues (shared history, single tool execution, message-based pruning) remain in the codebase.

### What I Did NOT Fix (But Should)

The core architectural problems remain:
- **Shared conversation history** - Still contaminates across tickets
- **Single tool execution** - Still ignores multiple tool_use blocks
- **Message-count pruning** - Still vulnerable to token limit rejections

These would require more substantial refactoring to fix properly. The improvements made are **tactical enhancements** to the retrieval system, not strategic fixes to the agent architecture.

### Impact

**Before:**
- "error code 619" → might miss net-001-b chunk (top_k cutoff)
- "docking station flickering" → returns nothing (keyword mismatch)
- Batch processing has cross-contamination, invalid message structures, and token limit risk

**After:**
- "error code 619" → catches regex pattern + top_k=10 ensures retrieval
- "docking station flickering" → matches "dock"/"docking" keywords → retrieves hw-001
- Batch processing still has the same architectural issues, but retrieval is more robust

The changes improve the retrieval pipeline but don't address the fundamental agent architecture problems identified in Q1-Q3.
