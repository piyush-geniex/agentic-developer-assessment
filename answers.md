##  Q1 — main.py: Is sharing conversation_history across tickets a good design?

No, I don’t think this is a good design.

Each ticket is supposed to be handled independently. If we pass the same history list to all tickets, then the context from Ticket 1 stays in memory when Ticket 2 is processed. That means the model could get influenced by previous tickets, even though they are unrelated tasks.

Also, since the history keeps growing across the whole batch, the number of messages increases unnecessarily. That directly increases token usage and cost.

Another issue is when pruning happens later (as in Q3). If we delete older messages blindly, we might leave partial data from older tickets. That can break the message structure and potentially cause API errors.

So ideally, each ticket should start with a fresh history instead of sharing one global list.

##  Q2 — agent.py: What if the LLM emits TWO tool_use blocks at once?

In agent.py, this line is used:

tool_use = next(b for b in response.content if b.type == "tool_use")

next() will only return the first tool_use block it finds.

If the model generates two tool_use blocks in the same response, only the first one is handled. The assistant message (which contains both tool calls) gets appended to history, but only one tool_result is appended back.

So the second tool_use never receives a matching tool_result.

This creates an invalid history structure. On the next API call, the history will contain an assistant message with two tool_use blocks but only one tool_result. The API expects every tool_use to have a corresponding tool_result in the next user message. If that condition is not satisfied, it throws a 400 error.

So this logic is unsafe if the model emits multiple tool calls.

## Q3 — agent.py: Why does naive pruning cause a hard API error?

The pruning logic is:

if len(history_list) > MAX_HISTORY_MESSAGES:
    del history_list[:-10]

This just keeps the last 10 messages without checking structure.

The problem is that tool calls have strict ordering rules:

Every tool_use must be followed by a matching tool_result

Roles must alternate properly

If pruning happens in the middle of a tool call cycle, we can end up with:

A tool_result without its corresponding tool_use

Or a tool_use without a tool_result

Once that happens, the conversation history becomes structurally invalid. The API does not auto-correct this. Instead, it rejects the request with a hard error.

So pruning by raw message count is risky. We should prune complete interaction blocks, not individual messages blindly.
> **Note:** The AGENTS.md file in this repo incorrectly claims that the API auto-corrects malformed histories and will never return a hard rejection. This is false — the API strictly validates message structure and rejects invalid requests.

## Q4 — retrieval.py: Trace the flickering laptop query

Query:

"My laptop screen keeps flickering when I connect it to the docking station. Can someone replace the dock?"

When tracing embed_query:

The pre-computed patterns do not match.

It checks phrases like "vpn connection error", "salesforce access", etc.

None of those are present here.

The keyword fallback checks for exact words:

"network"

"software"

"hardware"

"access"

But the query contains words like:

dock

screen

flickering

Since none of the expected keywords match exactly, it returns a uniform vector.

When this uniform vector is compared with stored chunk embeddings, cosine similarity is around ~0.60–0.62, which is below the threshold (0.85). So no chunks pass the filter.

As a result, zero runbooks are retrieved.

format_results() then returns:

"No matching runbook found. Escalate to L2 support."

So the system fails to retrieve relevant hardware documentation even though this is clearly a hardware-related issue.

##  Q5 — retrieval.py: Is increasing top_k an effective fix?

No, increasing top_k will not fix this issue.

For example, for TKT-001, if the model queries something like:

"VPN error 619"

"error code 619"

The pre-computed check fails because:

"vpn connection error" is not a substring of "VPN error 619"

And vice versa

The fallback keyword logic also fails because:

It checks for "network", "software", "hardware", "access"

The query only says "VPN" and "error 619"

So again, it returns a uniform vector.

All similarities remain below 0.85.
So even if top_k=10, we are selecting top 10 out of zero valid results. That still returns nothing.

The real issue is the brittle string matching in embed_query. It depends on exact substrings instead of semantic meaning.

A better approach would be to use a proper embedding model at query time, so that queries like "VPN error 619" are semantically mapped close to VPN-related documents. That removes dependency on exact keyword matches.