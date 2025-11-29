# EvoAgentX Complete Memory Graph & Development Guide

## Core Identity

**EvoAgentX** is an open-source framework for building, evaluating, and evolving LLM-based agents and agentic workflows in an automated, modular, and goal-driven manner. It enables self-evolving agent ecosystems where AI agents can be constructed, assessed, and optimized through iterative feedback loops.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              EvoAgentX Framework                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐     │
│  │   Models    │   │   Agents    │   │   Actions   │   │    Tools    │     │
│  │ (LLM Layer) │◄──│  (Agent     │◄──│  (Task      │◄──│ (External   │     │
│  │             │   │   Manager)  │   │   Units)    │   │  Capabilities)    │
│  └──────┬──────┘   └──────┬──────┘   └──────┬──────┘   └──────┬──────┘     │
│         │                 │                 │                 │             │
│         ▼                 ▼                 ▼                 ▼             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                        Workflow Layer                                │   │
│  │  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐               │   │
│  │  │ WorkFlow    │   │ WorkFlow    │   │ Action      │               │   │
│  │  │ Generator   │──▶│ Graph       │──▶│ Graph       │               │   │
│  │  └─────────────┘   └─────────────┘   └─────────────┘               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│         │                                                                   │
│         ▼                                                                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      Optimization Layer                              │   │
│  │  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐        │   │
│  │  │  SEW   │  │ AFlow  │  │TextGrad│  │EvoPrompt│  │ Others │        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│         │                                                                   │
│         ▼                                                                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    Evaluation & Memory Layer                         │   │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐    │   │
│  │  │ Evaluator  │  │ Benchmarks │  │ RAG Engine │  │  Storage   │    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Core Components Deep Dive

### 1. LLM Models Layer

The unified interface for interacting with language model providers.

#### Supported Providers

| Provider | Config Class | LLM Class | Key Parameter |
|----------|-------------|-----------|---------------|
| OpenAI | `OpenAILLMConfig` | `OpenAILLM` | `openai_key` |
| LiteLLM (100+ APIs) | `LiteLLMConfig` | `LiteLLM` | Various |
| SiliconFlow | `SiliconFlowConfig` | `SiliconFlowLLM` | `siliconflow_key` |
| OpenRouter | `OpenRouterConfig` | `OpenRouterLLM` | `openrouter_key` |
| Aliyun (Qwen) | `AliyunLLMConfig` | `AliyunLLM` | `aliyun_api_key` |
| Local (Ollama/vLLM) | `LiteLLMConfig` | `LiteLLM` | `api_base`, `is_local=True` |

#### Usage Pattern

```python
from evoagentx.models import OpenAILLMConfig, OpenAILLM

config = OpenAILLMConfig(
    model="gpt-4o-mini",
    openai_key="your-key",
    temperature=0.7,
    max_tokens=1000,
    stream=True,
    output_response=True
)
llm = OpenAILLM(config=config)

# Generate with parsing
response = llm.generate(
    prompt="Your prompt",
    system_message="System context",
    parser=OutputParser,  # Optional structured output
    parse_mode="json"     # str, json, xml, title, custom
)
```

#### Parse Modes

- **`str`**: Raw output as-is for each field
- **`json`**: Extracts fields from JSON in output
- **`xml`**: Extracts content from XML tags
- **`title`**: Extracts from markdown sections (## {title})
- **`custom`**: Uses custom `parse_func`

---

### 2. Agent System

#### Agent Architecture

```
Agent
├── LLM (reasoning engine)
├── Actions[] (operational units)
│   ├── prompt (task-specific template)
│   ├── inputs_format (ActionInput)
│   ├── outputs_format (ActionOutput)
│   └── tools[] (optional)
├── Short-term Memory (conversation context)
└── Long-term Memory (persistent knowledge, optional)
```

#### Creating Agents

**Basic Agent:**
```python
from evoagentx.agents import Agent
from evoagentx.actions import Action, ActionInput, ActionOutput

class MyInput(ActionInput):
    question: str

class MyOutput(ActionOutput):
    answer: str

class MyAction(Action):
    def __init__(self):
        super().__init__(
            name="my_action",
            description="Does something",
            prompt="Answer: {question}",
            inputs_format=MyInput,
            outputs_format=MyOutput
        )

    def execute(self, llm, inputs, **kwargs):
        prompt = self.prompt.format(**inputs)
        return llm.generate(prompt=prompt, parser=self.outputs_format)

agent = Agent(
    name="MyAgent",
    description="A helpful agent",
    llm_config=llm_config,
    actions=[MyAction()]
)

result = agent(action_name="my_action", action_input_data={"question": "Hello?"})
```

**CustomizeAgent (No-Code):**
```python
from evoagentx.agents import CustomizeAgent

agent = CustomizeAgent(
    name="CodeWriter",
    description="Writes Python code",
    prompt="Write code for: {requirement}",
    llm_config=config,
    inputs=[{"name": "requirement", "type": "string", "description": "What to code"}],
    outputs=[{"name": "code", "type": "string", "description": "Generated code"}],
    parse_mode="custom",
    parse_func=lambda content: {"code": extract_code_blocks(content)[0]},
    tools=[FileToolkit()]  # Optional tools
)
```

#### Agent Manager

```python
from evoagentx.agents import AgentManager

agent_manager = AgentManager()
agent_manager.add_agents(agents=[agent1, agent2])
agent_manager.add_agents_from_workflow(workflow_graph, llm_config=config)
```

---

### 3. Workflow System

#### Workflow Hierarchy

```
WorkFlowGenerator → WorkFlowGraph → WorkFlow (execution)
                           │
                           ├── WorkFlowNode[]
                           │   ├── name, description
                           │   ├── inputs[], outputs[]
                           │   ├── agents[] OR action_graph
                           │   └── status (PENDING|RUNNING|COMPLETED|FAILED)
                           │
                           └── WorkFlowEdge[]
                               ├── source, target
                               └── priority
```

#### Automatic Workflow Generation

```python
from evoagentx.workflow import WorkFlowGenerator, WorkFlowGraph, WorkFlow
from evoagentx.agents import AgentManager

# Generate from goal
goal = "Create a Tetris game in HTML"
wf_generator = WorkFlowGenerator(llm=llm)
workflow_graph = wf_generator.generate_workflow(goal=goal)

# Visualize and save
workflow_graph.display()
workflow_graph.save_module("workflow.json")

# Execute
agent_manager = AgentManager()
agent_manager.add_agents_from_workflow(workflow_graph, llm_config=config)
workflow = WorkFlow(graph=workflow_graph, agent_manager=agent_manager, llm=llm)
output = workflow.execute()
```

#### Sequential Workflow (Simplified)

```python
from evoagentx.workflow import SequentialWorkFlowGraph

tasks = [
    {
        "name": "Extract",
        "description": "Extract data",
        "inputs": [{"name": "source", "type": "string", "required": True}],
        "outputs": [{"name": "data", "type": "string", "required": True}],
        "prompt": "Extract from: {source}",
        "parse_mode": "str"
    },
    {
        "name": "Transform",
        "description": "Transform data",
        "inputs": [{"name": "data", "type": "string", "required": True}],
        "outputs": [{"name": "result", "type": "string", "required": True}],
        "prompt": "Transform: {data}",
        "parse_mode": "str"
    }
]

graph = SequentialWorkFlowGraph(goal="ETL Pipeline", tasks=tasks)
```

#### Action Graph (Fine-Grained Control)

```python
from evoagentx.workflow import ActionGraph
from evoagentx.workflow.operators import Custom

class MyActionGraph(ActionGraph):
    def __init__(self, llm_config, **kwargs):
        super().__init__(name="MyGraph", llm_config=llm_config, **kwargs)
        self.step1 = Custom(self._llm)
        self.step2 = Custom(self._llm)

    def execute(self, input_text: str) -> dict:
        result1 = self.step1(input=input_text, instruction="Analyze")["response"]
        result2 = self.step2(input=result1, instruction="Summarize")["response"]
        return {"summary": result2}
```

---

### 4. Tools & MCP Integration

#### Built-in Tool Categories

| Category | Tools | Description |
|----------|-------|-------------|
| Code | `PythonInterpreter`, `DockerExecutor` | Code execution |
| Search | `GoogleSearch`, `WikipediaSearch`, `ArxivSearch` | Information retrieval |
| Filesystem | `FileToolkit` (read/write) | File operations |
| Databases | `MongoDB`, `PostgreSQL`, `FAISS` | Data storage |
| Images | `OpenAIImageToolkit`, `FluxImageToolkit` | Image gen/edit/analysis |
| Browser | `BrowserToolkit` | Web automation |

#### Using MCP Tools

```python
from evoagentx.tools import MCPToolkit

# From config file
toolkit = MCPToolkit(config_path="mcp.config")
tools = toolkit.get_toolkits()

# Use with agent
agent = CustomizeAgent(
    name="MCPAgent",
    tools=tools,
    # ... other config
)

# Clean up
toolkit.disconnect()
```

**MCP Config Format:**
```json
{
    "mcpServers": {
        "arxiv": {
            "command": "uv",
            "args": ["tool", "run", "arxiv-mcp-server"],
            "timeout": 45
        }
    }
}
```

---

### 5. RAG (Retrieval-Augmented Generation)

```python
from evoagentx.rag import RAGEngine
from evoagentx.rag.rag_config import RAGConfig, ReaderConfig, ChunkerConfig, EmbeddingConfig
from evoagentx.storages.base import StorageHandler

# Configure
rag_config = RAGConfig(
    reader=ReaderConfig(recursive=True),
    chunker=ChunkerConfig(strategy="simple", chunk_size=512),
    embedding=EmbeddingConfig(provider="openai", model_name="text-embedding-ada-002"),
    index=IndexConfig(index_type="vector"),
    retrieval=RetrievalConfig(top_k=10, similarity_cutoff=0.3)
)

# Initialize
rag_engine = RAGEngine(config=rag_config, storage_handler=storage_handler)

# Index documents
corpus = rag_engine.read(file_paths="./docs", filter_file_by_suffix=[".txt", ".pdf"])
rag_engine.add(index_type="vector", nodes=corpus, corpus_id="my_corpus")

# Query
from evoagentx.rag.schema import Query
result = rag_engine.query(Query(query_str="What is X?", top_k=5), corpus_id="my_corpus")
```

---

### 6. Optimization System

#### Available Optimizers

| Optimizer | What it Optimizes | Algorithm |
|-----------|-------------------|-----------|
| **SEW** | Prompts + Workflow Structure | Self-Evolving Workflow |
| **AFlow** | Workflow Operators | Operator-based evolution |
| **TextGrad** | Prompts + System Prompts | Gradient-like text feedback |
| **EvoPrompt** | Prompts | GA/DE evolutionary algorithms |

#### SEW Optimizer Example

```python
from evoagentx.optimizers import SEWOptimizer
from evoagentx.workflow import SEWWorkFlowGraph

sew_graph = SEWWorkFlowGraph(llm_config=config)

optimizer = SEWOptimizer(
    graph=sew_graph,
    evaluator=evaluator,
    llm=llm,
    max_steps=10,
    repr_scheme="python",
    optimize_mode="prompt",  # or "structure" or "all"
    order="zero-order"
)

optimizer.optimize(dataset=benchmark)
metrics = optimizer.evaluate(dataset=benchmark, eval_mode="test")
optimizer.save("optimized_workflow.json")
```

#### TextGrad Optimizer Example

```python
from evoagentx.optimizers import TextGradOptimizer

optimizer = TextGradOptimizer(
    graph=workflow_graph,
    optimize_mode="all",  # "instruction", "system_prompt", or "all"
    executor_llm=executor_llm,
    optimizer_llm=optimizer_llm,
    batch_size=3,
    max_steps=20,
    evaluator=evaluator,
    rollback=True
)

optimizer.optimize(dataset=dataset)
optimizer.restore_best_graph()
```

---

### 7. Benchmarks & Evaluation

#### Available Benchmarks

| Task Type | Benchmarks | Metrics |
|-----------|------------|---------|
| QA | NQ, HotPotQA | EM, F1, ACC |
| Math | GSM8K, MATH | Solve Rate |
| Code | HumanEval, MBPP, LiveCodeBench | pass@k |

#### Evaluator Usage

```python
from evoagentx.evaluators import Evaluator
from evoagentx.benchmark import HumanEval

def collate_func(example):
    return {"problem": example["prompt"]}

evaluator = Evaluator(
    llm=llm,
    agent_manager=agent_manager,
    collate_func=collate_func,
    num_workers=4,
    verbose=True
)

results = evaluator.evaluate(
    graph=workflow_graph,
    benchmark=HumanEval(),
    eval_mode="test",
    sample_k=100
)
```

---

### 8. Human-in-the-Loop (HITL)

```python
from evoagentx.hitl import HITLManager, HITLInterceptorAgent, HITLUserInputCollectorAgent

# Enable HITL
hitl_manager = HITLManager()
hitl_manager.activate()

# Approval interceptor
interceptor = HITLInterceptorAgent(
    target_agent_name="EmailSender",
    target_action_name="SendAction",
    interaction_type=HITLInteractionType.APPROVE_REJECT,
    mode=HITLMode.PRE_EXECUTION
)

# User input collector
collector = HITLUserInputCollectorAgent(
    name="UserProfileCollector",
    input_fields={
        "user_name": {"type": "string", "required": True},
        "user_email": {"type": "string", "required": True}
    }
)

# Add to workflow
workflow = WorkFlow(graph=graph, llm=llm, hitl_manager=hitl_manager)
```

---

### 9. Multi-Agent Debate

```python
from evoagentx.frameworks.multi_agent_debate import MultiAgentDebateActionGraph

debate = MultiAgentDebateActionGraph(
    llm_config=llm_config,
    debater_agents=custom_agents,  # Optional
    judge_agent=judge,  # Optional
)

result = debate.execute(
    problem="Should we use AI for X?",
    num_agents=3,
    num_rounds=3,
    judge_mode="llm_judge",  # or "self_consistency"
    transcript_mode="prev"   # or "all"
)
```

---

### 10. Storage & Persistence

```python
from evoagentx.storages.base import StorageHandler
from evoagentx.storages.storages_config import StoreConfig, DBConfig, VectorStoreConfig

config = StoreConfig(
    dbConfig=DBConfig(db_name="sqlite", path="storage.db"),
    vectorConfig=VectorStoreConfig(vector_name="faiss", dimensions=1536),
    path="./data"
)

storage = StorageHandler(storageConfig=config)

# Save/Load agents and workflows
storage.save_agent({"name": "agent1", "content": {...}})
agent = storage.load_agent("agent1")

storage.save_workflow({"name": "workflow1", "content": {...}})
workflow = storage.load_workflow("workflow1")
```

---

## Development Patterns

### Pattern 1: Goal-Driven Workflow

```python
# 1. Define goal
goal = "Analyze stock data and generate investment report"

# 2. Generate workflow
generator = WorkFlowGenerator(llm=llm, tools=toolkits)
graph = generator.generate_workflow(goal=goal)

# 3. Execute
agent_manager = AgentManager()
agent_manager.add_agents_from_workflow(graph, llm_config=config)
workflow = WorkFlow(graph=graph, agent_manager=agent_manager, llm=llm)
result = workflow.execute(inputs={"stock_symbol": "AAPL"})
```

### Pattern 2: Custom Agent Pipeline

```python
# 1. Define specialized agents
researcher = CustomizeAgent(name="Researcher", ...)
analyst = CustomizeAgent(name="Analyst", ...)
writer = CustomizeAgent(name="Writer", ...)

# 2. Build workflow graph
nodes = [
    WorkFlowNode(name="Research", agents=[researcher], ...),
    WorkFlowNode(name="Analyze", agents=[analyst], ...),
    WorkFlowNode(name="Write", agents=[writer], ...)
]
edges = [
    WorkFlowEdge(source="Research", target="Analyze"),
    WorkFlowEdge(source="Analyze", target="Write")
]
graph = WorkFlowGraph(goal="Research Report", nodes=nodes, edges=edges)

# 3. Execute
workflow = WorkFlow(graph=graph, agent_manager=agent_manager, llm=llm)
result = workflow.execute()
```

### Pattern 3: Self-Optimizing System

```python
# 1. Define initial workflow
initial_graph = SequentialWorkFlowGraph.from_dict(task_config)

# 2. Set up evaluation
evaluator = Evaluator(llm=llm, agent_manager=agent_manager, ...)

# 3. Optimize
optimizer = TextGradOptimizer(
    graph=initial_graph,
    evaluator=evaluator,
    optimizer_llm=strong_llm,
    executor_llm=fast_llm
)
optimizer.optimize(dataset=training_data)

# 4. Deploy optimized workflow
optimizer.restore_best_graph()
optimizer.save("production_workflow.json")
```

### Pattern 4: RAG-Enhanced Agent

```python
# 1. Index knowledge base
rag_engine = RAGEngine(config=rag_config, storage_handler=storage)
corpus = rag_engine.read(file_paths="./knowledge_base")
rag_engine.add(index_type="vector", nodes=corpus, corpus_id="kb")

# 2. Create RAG-aware action
class RAGAction(Action):
    def execute(self, llm, inputs, **kwargs):
        query = inputs["question"]
        context = rag_engine.query(Query(query_str=query, top_k=5))
        augmented_prompt = f"Context:\n{context}\n\nQuestion: {query}"
        return llm.generate(prompt=augmented_prompt)

# 3. Use in agent
rag_agent = Agent(name="RAGAgent", actions=[RAGAction()], llm_config=config)
```

---

## Quick Reference

### Import Patterns

```python
# Models
from evoagentx.models import OpenAILLMConfig, OpenAILLM, LiteLLMConfig, LiteLLM

# Agents
from evoagentx.agents import Agent, CustomizeAgent, AgentManager

# Actions
from evoagentx.actions import Action, ActionInput, ActionOutput

# Workflow
from evoagentx.workflow import WorkFlowGenerator, WorkFlowGraph, WorkFlow
from evoagentx.workflow import SequentialWorkFlowGraph, ActionGraph
from evoagentx.workflow.workflow_graph import WorkFlowNode, WorkFlowEdge

# Tools
from evoagentx.tools import MCPToolkit, FileToolkit

# RAG
from evoagentx.rag import RAGEngine
from evoagentx.rag.rag_config import RAGConfig

# Optimizers
from evoagentx.optimizers import SEWOptimizer, TextGradOptimizer, AFlowOptimizer

# Evaluation
from evoagentx.evaluators import Evaluator
from evoagentx.benchmark import HumanEval, GSM8K, HotPotQA, MATH

# HITL
from evoagentx.hitl import HITLManager, HITLInterceptorAgent

# Prompts
from evoagentx.prompts import StringTemplate, ChatTemplate

# Storage
from evoagentx.storages.base import StorageHandler

# Utilities
from evoagentx.core.callbacks import suppress_logger_info
from evoagentx.core.module_utils import extract_code_blocks
```

### Configuration Checklist

- [ ] Set `OPENAI_API_KEY` (or other provider keys)
- [ ] Configure LLM with appropriate model and parameters
- [ ] Define inputs/outputs schemas for custom agents
- [ ] Set up AgentManager for workflow execution
- [ ] Configure storage for persistence (optional)
- [ ] Set up evaluator for optimization (if using optimizers)

### Common Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `temperature` | 0.7 | Randomness (0-1) |
| `max_tokens` | 1000 | Max output length |
| `stream` | False | Enable streaming |
| `parse_mode` | "title" | Output parsing mode |
| `num_workers` | 1 | Parallel workers |

---

## Reasoning Guide for Agentic Workflows

### Step 1: Understand the Goal
- What is the end objective?
- What are the inputs and expected outputs?
- What constraints exist (time, resources, accuracy)?

### Step 2: Decompose into Tasks
- Break complex goals into discrete steps
- Identify dependencies between tasks
- Determine if tasks can run in parallel

### Step 3: Design Agent Roles
- What specialized capabilities does each task need?
- What tools are required?
- What prompts will guide agent behavior?

### Step 4: Choose Architecture
- **Single Agent**: Simple tasks, single domain
- **Sequential Workflow**: Multi-step, dependent tasks
- **Parallel Workflow**: Independent tasks
- **Action Graph**: Fine-grained control needed
- **Multi-Agent Debate**: Complex decisions, multiple perspectives

### Step 5: Implement & Test
- Start with simple prompts
- Use structured outputs where possible
- Add tools as needed
- Test with representative data

### Step 6: Optimize
- Use TextGrad for prompt optimization
- Use SEW for workflow structure optimization
- Evaluate on benchmark datasets
- Iterate based on metrics

### Step 7: Deploy
- Save optimized workflows
- Set up persistent storage
- Add HITL for critical decisions
- Monitor and maintain

---

## Documentation Reference

All detailed documentation is available in the `/docs` folder:

- `/docs/index.md` - Framework overview
- `/docs/installation.md` - Setup guide
- `/docs/quickstart.md` - Getting started
- `/docs/modules/` - Component documentation
- `/docs/tutorial/` - Step-by-step guides
- `/docs/api/` - API reference
