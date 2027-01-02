# AI / LLM Engineering — Learning Roadmap & Curated Resources

## Learning Objective

Move from understanding LLM fundamentals to building reliable, production-ready AI applications that combine retrieval, tools, workflows, and backend engineering.

---

# Topics 

## 1. AI, ML, Deep Learning and Neural Networks

**What we covered:**
- AI vs. ML vs. Deep Learning
- Basic neural network concepts
- How models learn
- Introduction to generative AI

**Resources:**
- [Google — Introduction to Generative AI](https://www.cloudskillsboost.google/course_templates/536)
- [3Blue1Brown — Neural Networks](https://www.3blue1brown.com/topics/neural-networks)

## 2. Transformers and Attention

**What we covered:**
- Why transformers matter
- Attention mechanism
- High-level working of transformers
- How attention helps models understand relationships between tokens

The objective was conceptual understanding, not implementing a transformer from scratch.

**Resources:**
- [3Blue1Brown — Neural Networks and Attention](https://www.3blue1brown.com/topics/neural-networks)

## 3. LLM Fundamentals and Prompt Engineering

**What we covered:**
- Tokens and tokenisation
- Next-token prediction
- Pretraining, fine-tuning and inference
- Context windows
- Hallucinations
- Temperature
- System and user prompts
- Zero-shot and few-shot prompting
- Structured outputs
- Prompt injection

**Practical work:**

Built a complaint classifier using the OpenAI Python SDK and structured output schemas.

**Resources:**
- [OpenAI API Documentation](https://platform.openai.com/docs/)
- [OpenAI — Prompt Engineering](https://platform.openai.com/docs/guides/prompt-engineering)
- [OpenAI — Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs)

## 4. Embeddings, Vector Databases and Semantic Search

**What we covered:**
- What embeddings are
- Semantic similarity
- Cosine similarity, dot product and Euclidean distance
- Vector databases
- Metadata
- Approximate Nearest Neighbour (ANN) search
- Top-K retrieval

**Practical work:**
- FAQ similarity exercise
- PC Emporium Chroma project
- Using `text-embedding-3-small`
- Storing and retrieving embeddings using ChromaDB

**Resources:**
- [OpenAI — Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [Chroma Documentation](https://docs.trychroma.com/)

## 5. Retrieval-Augmented Generation (RAG)

**What we covered:**
- What RAG solves
- Document loading
- Text chunking
- Embedding and indexing
- Retrieval
- Context construction
- Grounded answer generation
- Fallback when context is insufficient
- Hybrid search
- Reranking
- Query rewriting
- Retrieval and answer evaluation

**Practical work:**

Built a knowledge-base assistant using Python, embeddings and a vector database.

**Resources:**
- [Pinecone — RAG Overview](https://www.pinecone.io/learn/retrieval-augmented-generation/)
- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [Microsoft — RAG Overview](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview)

## 6. Tool Calling / Function Calling

**What we covered:**
- What tools are and why LLMs need them
- Function/tool schemas
- How an LLM selects a tool
- Application-side tool execution
- Returning tool results to the LLM
- Multiple tools
- Tool execution loops
- Validation and security
- Why the application, rather than the LLM, controls actual execution

**Resources:**
- [OpenAI — Function Calling](https://platform.openai.com/docs/guides/function-calling)
- [Anthropic — Tool Use](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/overview)

## 7. AI Agents

**What we covered:**
- LLM vs. chatbot vs. workflow vs. agent
- Agent architecture and components
- Tool selection
- Multi-step execution
- Short-term vs. long-term memory
- Single-agent vs. multi-agent systems
- Agent autonomy
- Human-in-the-loop
- When NOT to use agents

**Resources:**
- [Hugging Face — AI Agents Course](https://huggingface.co/learn/agents-course/)
- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)

## 8. LangChain

**What we covered:**
- Models
- Prompts
- Output parsers
- Document loaders
- Text splitters
- Embeddings
- Vector stores
- Retrievers
- Chains
- LCEL (LangChain Expression Language)
- Tool integration
- LangChain vs. direct API implementation

**Resources:**
- [LangChain Documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [DeepLearning.AI — LangChain for LLM Application Development](https://www.deeplearning.ai/short-courses/langchain-for-llm-application-development/)

## 9. LangGraph

**What we covered:**
- StateGraph
- Nodes and edges
- State and MessagesState
- Conditional edges
- Routing
- Reducers
- Loops and graph execution
- Checkpointing
- Thread IDs
- Human-in-the-loop

**Resources:**
- [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangChain Academy](https://academy.langchain.com/)

## 10. Agentic RAG

**What we covered:**
- Query generation or direct response
- Retrieval through a tool
- Document grading
- Question rewriting when retrieval is weak
- Grounded answer generation
- Conditional routing
- Graph loops
- Persistent Chroma storage
- Separating ingestion from querying
- LangGraph implementation of an Agentic RAG workflow

**Resources:**
- [LangGraph — Agentic RAG Tutorial](https://docs.langchain.com/oss/python/langgraph/agentic-rag)
- [Lilian Weng — Reward Hacking](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)
- [Lilian Weng — Hallucination](https://lilianweng.github.io/posts/2024-07-07-hallucination/)
- [Lilian Weng — Video Diffusion](https://lilianweng.github.io/posts/2024-04-12-diffusion-video/)

**Implementation checkpoint:**
- Finish the Agentic RAG implementation.
- Test successful retrieval.
- Test poor retrieval and question rewriting.
- Test fallback behaviour.
- Understand the graph execution and routing rather than just following the tutorial.


## 11. LLM Evaluation

**What we covered:**

### Retrieval Evaluation
- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Retrieval relevance

### Answer Evaluation
- Answer relevance
- Faithfulness
- Groundedness
- Hallucination detection

### Evaluation Techniques
- Building evaluation datasets
- LLM-as-a-judge
- Prompt and model regression testing
- Evaluating agent trajectories
- Evaluating tool calls

**Resources:**
- [LangSmith — Evaluation](https://docs.langchain.com/langsmith/evaluation)
- [Ragas Documentation](https://docs.ragas.io/)
- [OpenAI — Evals](https://platform.openai.com/docs/guides/evals)

**Practical exercise:**

Create a small evaluation dataset containing questions, expected evidence and expected answer properties. Run it against the RAG implementation and track retrieval and answer quality.

## 12. AI Security and Reliability

**What we covered:**
- Prompt injection
- Indirect prompt injection
- Data leakage
- Access control
- Tool permissions and validation
- Guardrails
- Output validation
- Rate limits
- Retries and timeouts
- Handling model/API failures
- Preventing unsafe tool execution

**Resources:**
- [OWASP — Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/)
- [NIST — AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)

## 13. Production AI Engineering

This is where backend engineering knowledge becomes particularly useful.

**What we covered:**

### Backend Integration
- FastAPI
- Async execution
- Streaming responses
- Background jobs and queues
- API design

### Storage and State
- PostgreSQL
- pgvector
- Redis
- Conversation persistence
- Agent state persistence

### Production Readiness
- Observability
- Tracing
- Cost monitoring
- Token optimisation
- Model selection
- Docker
- Deployment

**Resources:**
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [pgvector](https://github.com/pgvector/pgvector)
- [LangSmith Documentation](https://docs.langchain.com/langsmith/home)

---
