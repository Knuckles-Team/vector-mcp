# Chroma

Connects to Chroma so you can search stored documents by meaning or keywords, add new documents, and delete collections.

**Ask your agent**

- Which collections are stored in the vector database?
- Find documents about warehouse delivery delays.
- How many documents are in this collection?

**Use it through Arbora.** Connect your assistant once with `arbora plugin install --harness <your harness>`,
then ask in plain words, or look for its tools with `find(intent="Chroma tools")`. [How to use Arbora](/use/).

**Install it on its own**

```
pip install vector-mcp
```

**What needs your approval.** Anything that changes data asks first, for example `vector_add_documents`, `vector_create_collection`, `vector_delete_collection`.
