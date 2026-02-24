IT Helpdesk Triage Agent Assessment - Solutions
------------------------------------------------
Name: LAXMINARSHIMHA
Email: lnsunduri2000@gmail.com
Job Title: AI/ML ENGINEER

Q1: Design Choices — Architecture
ANS:
No, this is a poor design choice for this use case.
Reason:
- Each ticket represents a different user with a different problem
- Ticket TKT-001 (VPN issue) history remains in memory when processing TKT-002 (Salesforce access)
- This creates cross-contamination between unrelated tickets
- The model might confuse contexts or apply patterns from one ticket to another
- Wastes tokens on irrelevant conversation history
- Could potentially leak sensitive information between different users' tickets
we have to do this:  Each ticket should have its own isolated conversation_history, or share history only within the same ticket/user session.
------------------------------------------------------------------------------------
Q2: Trace the State
ANS:
Looking at this code in `agent.py`:
```python
tool_use = next(b for b in response.content if b.type == "tool_use")
```
Trace:
1. The `next()` function returns only the FIRST `tool_use` block
2. The second `tool_use` block is completely ignored
3. Only ONE `search_runbooks()` call is executed (for the first tool)
4. The assistant message containing BOTH tool_use blocks is appended to history
5. Only ONE tool_result (for the first tool) is appended to history

Yes, critical information is lost. The second tool call is never executed, but the conversation history shows the assistant requested it. This creates an inconsistent state where:
- The model expects results from both tools
- Only one tool_result is provided
- The second tool request remains unresolved
- This will likely confuse the model in subsequent turns

-----------------------------------------------------------------------------

Q3: Predict the Failure Mode
ANS:
The pruning function keeps the last 10 messages:
```python
if len(history_list) > MAX_HISTORY_MESSAGES:
    del history_list[:-MAX_HISTORY_MESSAGES]
```
The problem is to the API enforces a token limit, not a message count limit. This pruning only considers the number of messages, not their size.
Failure Scenario:
- Message 1: "Help" (2 tokens)
- Message 2: Assistant with tool_use (50 tokens)
- Message 3: Tool result with entire runbook chunks (5,000 tokens)
- Message 4: "Another issue" (3 tokens)
- Message 5: Assistant response (200 tokens)
- ... and so on

Even with only 10 messages, if each contains large tool results with runbook content, the total could easily exceed the model's context window (e.g., 200k tokens).

Result: The API will reject the request with a context length error despite having only 10 messages in the list.

What we have to do this:  Prune based on token count, not message count, or implement sliding window with token-aware truncation.

---------------------------------------------------------------------------------
Q4: What happens with THIS input?

Query: "My laptop screen keeps flickering when I connect it to the docking station. Can someone replace the dock?"

Trace through retrieval.py:
1. embed_query() is called:
   - Checks `QUERY_EMBEDDINGS`: "flickering" not found in pre-computed patterns
   - Falls back to category keyword matching

2. Category keyword check:
   - "network" in query? No
   - "software" in query? No
   - "hardware" in query? No (the word "hardware" doesn't appear)
   - "access" in query? No
3. Result: Returns base embedding: `[0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]`

4. Similarity calculation:
   - This generic, uniform embedding is compared against highly specialized chunk embeddings
   - Example: hw-001 has `[0.04, 0.06, 0.93, 0.03, 0.05, 0.08, 0.90, 0.04]`
   - The cosine similarity between uniform [0.25... and specialized embeddings will be much lower than 0.85

Chunks returned:None
Explanation: The query doesn't contain any category keywords, so it receives a generic uniform embedding. This embedding won't achieve the 0.85 similarity threshold with any of the specialized chunk embeddings. The `format_results()` function returns: "No matching runbook found. Escalate to L2 support."

----------------------------------------------------------------------------
Q5: Fix Evaluation

TKT-001: "error code 619" - Model recommends generic VPN steps instead of the specific 619 fix.

Proposed fix:Increase `top_k` from 3 to 10.
Is this effective?
Partially, but it's treating the symptom, not the cause. It might accidentally include the right chunk, but at the cost of adding 7 irrelevant chunks.
Actual root cause:
The pre-computed query embedding for "vpn connection error" is:
```python
[0.89, 0.10, 0.05, 0.03, 0.85, 0.12, 0.07, 0.04]
```
This embedding is generic - it doesn't capture the specificity of "error 619". Both chunks score similarly:
- net-001-a (general VPN steps): High similarity
- net-001-b (error 619 specific): Also high similarity

The problem is that the embedding doesn't differentiate between general troubleshooting and specific error codes.

The Better thing we have to do is:
1. Improve embed_query() to detect error codes
2. Hybrid search:Combine semantic similarity with keyword matching
3. Better chunking strategy
4. Query expansion
Recommendation: Implement hybrid search (semantic + keyword) as it's the most practical immediate fix.

   Name: LAXMINARASHIMHA
   Email: lnsunduri2000@gmail.com
    Job: AI/ML Engineer
