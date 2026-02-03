# Agent Loop Architecture

This document describes how the agent loop works in verl-tool, a unified framework for training tool-using language models with reinforcement learning.

## Overview

The agent loop is the core component that orchestrates interactions between language models and external tools. It manages the generate-execute-observe cycle that enables LLMs to learn tool usage through RL.

## File Structure

```
verl_tool/agent_loop/
├── __init__.py              # Exports and registers agent loops
├── agent_loop.py            # Core classes: AgentLoopManager, AgentLoopWorker,
│                            # AsyncLLMServerManager, AgentLoopBase
├── verltool_agent_loop.py   # VerlToolAgentLoop - main implementation
├── vision_process.py        # Image/video fetching and smart resize
└── vision_utils.py          # Encode/decode utilities for images and video
```

## Architecture Diagram

```
                              +----------------------------------+
                              |        Training Loop             |
                              |      (AgentRayPPOTrainer)        |
                              +----------------+-----------------+
                                               |
                                               | DataProto batch
                                               v
+----------------------------------------------------------------------------------------------+
|                              AgentLoopManager                                                |
|  - Creates vLLM server replicas (shared pool)                                                |
|  - Creates AgentLoopWorker actors (passes same server handles to all)                        |
|  - Chunks batches across workers, collects outputs                                           |
+----------------------------------------------------------------------------------------------+
           |                                                        |
           | creates once                                           | distributes work
           v                                                        v
+---------------------+                          +------------------------------------------+
| Shared vLLM Pool    |                          |           AgentLoopWorkers              |
|---------------------|                          |------------------------------------------|
| +-------+ +-------+ |                          | +----------------+  +----------------+  |
| | vLLM  | | vLLM  | |<─────────────────────────| | Worker 1       |  | Worker N       |  |
| |Server | |Server | |   all workers share      | |  (Ray Actor)   |  |  (Ray Actor)   |  |
| |   0   | |   1   | |   the same pool of       | |----------------|  |----------------|  |
| +-------+ +-------+ |   server handles         | | AsyncLLMServer |  | AsyncLLMServer |  |
| +-------+           |                          | | Manager (own)  |  | Manager (own)  |  |
| | vLLM  |    ...    |                          | | - LB & routing |  | - LB & routing |  |
| |Server |           |                          | | - LRU cache    |  | - LRU cache    |  |
| |   2   |           |                          | +----------------+  +----------------+  |
| +-------+           |                          +------------------------------------------+
+---------------------+                                     |
                                                            | concurrent agent loops
                                                            v
                                         +------------------+-------------------+
                                         |                  |                   |
                                         v                  v                   v
                                  +------+------+   +-------+-----+   +---------+---+
                                  | AgentLoop 1 |   | AgentLoop 2 |   | AgentLoop M |
                                  +------+------+   +-------------+   +-------------+
                                         |
                                         | HTTP POST (action)
                                         v
                              +----------+-----------+
                              |     Tool Server      |
                              |  (FastAPI + Uvicorn) |
                              +----------+-----------+
                                         |
                                   +-----+------+------+------+
                                   |           |      |      |
                                   v           v      v      v
                              +----+----+ +----+--+ +-+---+ +--+------+
                              | Bash    | |Python | | SQL | | Browser |  ...
                              | Terminal| | Code  | |     | |         |
                              +---------+ +-------+ +-----+ +---------+
```

**Key point**: Each `AgentLoopWorker` has its **own** `AsyncLLMServerManager` instance
(for independent LRU caches and load balancing state), but they all route requests to
the **same shared pool** of vLLM server replicas.

## Single Agent Loop Execution Flow

```
     +-------------------+
     |   Input Prompt    |
     +--------+----------+
              |
              v
     +--------+----------+
     | Initialize State  |
     | - running_ids     |
     | - response_mask   |
     +--------+----------+
              |
              v
    +---------+---------+
    |  for step in      |<----------------------------------+
    |  range(max_turns) |                                   |
    +---------+---------+                                   |
              |                                             |
              v                                             |
    +---------+---------+                                   |
    |  LLM Generation   |                                   |
    |  (vLLM Server)    |                                   |
    +---------+---------+                                   |
              |                                             |
              | Generated tokens                            |
              v                                             |
    +---------+---------+                                   |
    | Append to         |                                   |
    | running_ids       |                                   |
    | mask = [1, 1, ...]|                                   |
    +---------+---------+                                   |
              |                                             |
              v                                             |
    +---------+---------+    No                             |
    | Action stop token +--------+                          |
    | found?            |        |                          |
    +---------+---------+        |                          |
              | Yes              |                          |
              v                  v                          |
    +---------+---------+  +-----+--------+                 |
    | Is last step?     |  | End Loop     |                 |
    +---------+---------+  | (no action)  |                 |
              | No         +--------------+                 |
              v                                             |
    +---------+---------+                                   |
    | Execute Action    |                                   |
    | (Tool Server)     |                                   |
    +---------+---------+                                   |
              |                                             |
              | Observation                                 |
              v                                             |
    +---------+---------+                                   |
    | Truncate if       |                                   |
    | > max_obs_length  |                                   |
    +---------+---------+                                   |
              |                                             |
              v                                             |
    +---------+---------+                                   |
    | Append obs to     |                                   |
    | running_ids       |                                   |
    | mask = [0, 0, ...]|  (masked from loss)               |
    +---------+---------+                                   |
              |                                             |
              v                                             |
    +---------+---------+    Yes                            |
    | Tool done?        +--------+                          |
    +---------+---------+        |                          |
              | No               v                          |
              |            +-----+--------+                 |
              +-----------># Next Turn    +-----------------+
                           +--------------+


                              |
                              v
                   +----------+----------+
                   |  AgentLoopOutput    |
                   |  - prompt_ids       |
                   |  - response_ids     |
                   |  - response_mask    |
                   |  - num_turns        |
                   +---------------------+
```

## Key Components

### AgentLoopManager

Coordinates distributed execution across multiple `AgentLoopWorker` Ray actors. Responsibilities:
- **Creates vLLM server replicas once** and passes the same handles to all workers
- **Creates AgentLoopWorker actors** distributed across cluster nodes (round-robin)
- Distributes prompt batches across workers (chunking)
- Collects outputs and computes aggregate metrics
- Supports sleep/wake for resource management (`free_cache_engine`)

### AgentLoopWorker (Ray Actor)

Executes agent loops for a subset of prompts. Features:
- Runs multiple agent loops concurrently (semaphore-limited)
- Post-processes outputs into padded tensors
- Handles multi-modal inputs (images, audio)

### VerlToolAgentLoop

The main agent loop implementation (`verltool_agent_loop.py:141`). Registered as `"verltool_agent"`.

**Core Logic** (`run()` method):
1. Generate tokens via vLLM until action stop token or max length
2. If action detected, send to tool server via HTTP (aiohttp)
3. Receive observation and append to sequence
4. Repeat until done or max_turns reached

**Key Features**:
- Async HTTP communication with tool server (with retry logic and timeouts)
- Multi-modal support: images use `<|vision_start|><|image_pad|><|vision_end|>` placeholders
- Audio support: uses `<|audio_bos|><|AUDIO|><|audio_eos|>` placeholders
- Observation truncation: left/right/middle strategies
- Statistics tracking: num_turns, valid_action, action_lengths, obs_lengths, etc.

### AsyncLLMServerManager

Client-side load balancer for LLM generation requests. Each `AgentLoopWorker` has its
own instance, but all instances share the same underlying vLLM server pool (via Ray
actor handles passed from `AgentLoopManager`).

- **Least-requests routing**: Routes to server with fewest active requests (heap-based)
- **Session stickiness**: Same `request_id` routes to same server (enables prefix caching)
- **LRU cache**: Each instance maintains its own cache mapping request IDs to servers (max 10,000 entries)

### Tool Server

FastAPI-based async server for tool execution:
- Receives action requests via HTTP
- Dispatches to appropriate tool (bash, python, browser, etc.)
- Returns observations, done flags, and validity

## Data Flow

```
Input DataProto
    |
    | prompts, metadata
    v
AgentLoopManager.generate_sequences()
    |
    | chunk batches
    v
AgentLoopWorker[0..N].generate_sequences()
    |
    | concurrent agent loops
    v
VerlToolAgentLoop.run()
    |
    +---> LLM Server (generate) ---> Tool Server (execute)
    |                                      |
    |<------------- observation -----------+
    |
    v
AgentLoopOutput
    |
    | pad, stack
    v
Output DataProto
    |
    | input_ids, response_mask, attention_mask, position_ids
    v
PPO Training
```

## Response Masking

The agent loop produces a `response_mask` that controls which tokens contribute to the RL loss:

| Token Type | Mask Value | Included in Loss |
|------------|------------|------------------|
| LLM-generated | 1 | Yes |
| Tool observation | 0 | No (configurable) |
| Padding | 0 | No |

This allows the model to learn from its own generations while ignoring environment feedback.

## Configuration

The `AgentActorConfig` dataclass (`verltool_agent_loop.py:74`) defines all agent parameters:

```python
@dataclass
class AgentActorConfig:
    # Core settings
    enable_agent: bool = True
    max_turns: int = 0                    # Max interaction turns (default 10 if 0)
    val_max_turns: int = 0                # Separate max turns for validation

    # Length limits
    max_response_length: int = None       # Max tokens in full response
    train_max_response_length: int = None # Training-specific limit
    val_max_response_length: int = None   # Validation-specific limit
    max_obs_length: int = None            # Max observation tokens (default 512)
    max_action_length: int = None         # Max tokens per action
    max_model_len: int = None             # Maximum model context length

    # Tool server
    tool_server_url: str = None           # URL for tool execution
    tool_call_timeout: int = None         # Timeout in seconds
    tool_call_max_retries: int = 1        # Retry attempts

    # Action detection
    action_stop_tokens: list = None       # Tokens that trigger tool calls

    # Response masking
    mask_observations: bool = True        # Mask tool outputs from loss
    mask_overlong_loss: bool = False      # Mask entire response if unfinished
    mask_void_traj: bool = False          # Mask if no valid action or answer

    # Observation truncation
    truncate_obs_side: str = 'middle'     # 'left', 'right', or 'middle'
    truncate_response_side: str = 'left'

    # Multi-turn RL (MTRL)
    enable_mtrl: bool = False             # Multi-turn RL formatting
    mtrl_role: str = "user"               # Role for MTRL observations
    mtrl_sep: str = None                  # Separator template

    # Concurrency
    max_concurrent_trajectories: int = 1024  # Global limit across all workers

    # Misc
    logprobs: bool = False                # Return token log probabilities
    retokenization: bool = False          # Re-tokenize after each turn
```

## Multi-Modal Support

The agent loop supports vision and audio inputs:

- **Qwen2VL**: Images encoded as base64 data URLs, position_ids have shape `[batch, 4, seq_len]`
- **Qwen2.5-Omni**: Audio integrated with placeholder tokens

Multi-modal data flows through the entire pipeline, from prompt to tool observations to final training tensors.

## Extension Points

To add a custom agent loop:

1. Subclass `AgentLoopBase`
2. Implement `async run(sampling_params, **kwargs) -> AgentLoopOutput`
3. Register with `@register("my_agent")`

To add a custom tool:

1. Subclass `BaseTool`
2. Implement `parse_action()` and `conduct_action()`
3. Register in tool server configuration

## Performance Considerations

- **Concurrency**: `max_concurrent_trajectories` controls parallel execution
- **Prefix caching**: Session stickiness enables vLLM prefix caching
- **Async rewards**: Reward computation can overlap with next rollout
- **Resource management**: `free_cache_engine` releases memory between iterations
