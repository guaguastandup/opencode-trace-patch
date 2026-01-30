# LMCache Trace & Analysis

A trace collection and analysis system for evaluating LLM KV cache effectiveness. This project helps analyze cache hit rates for different caching strategies (prefix matching vs substring matching) on real LLM API request/response patterns.

## Overview

When caching LLM prompts, choosing the right matching strategy is crucial:
- **Prefix matching**: Only matches prompts with common prefixes - simpler but may miss reusable content
- **Substring matching**: Finds common substrings throughout prompts - more complex but potentially higher hit rates

This tool captures real LLM API traces and simulates both strategies to help you make informed caching decisions.

## Project Structure

```
opencode-trace-patch/
├── proxy/                    # OpenAI API proxy server
│   ├── main.py              # FastAPI proxy that intercepts & logs requests
│   └── logs.jsonl           # Captured request/response logs
├── trace/                    # Trace processing & analysis
│   ├── raw_traces/          # Raw trace files (input)
│   ├── traces/              # Processed traces (output)
│   ├── convert.py           # Convert raw traces to flattened format
│   ├── prefix_analysis.py   # Analyze cache hit rates
│   └── example.jsonl        # Example trace data
└── opencode.json            # OpenCode configuration
```

## Installation

```bash
# Install dependencies
pip install fastapi uvicorn httpx transformers torch matplotlib tqdm
```

## Usage

### 1. Start the Proxy Server

The proxy intercepts OpenAI API requests and logs them for analysis:

```bash
cd proxy
python main.py
```

Edit `proxy/main.py` to configure:
- `MY_API_KEY`: Your OpenAI API key
- `TARGET_URL`: Default is `https://api.openai.com`
- `LOG_FILE`: Output log file (default: `logs3.jsonl`)

The proxy runs on `http://0.0.0.0:3000`.

### 2. Configure OpenCode

Use `opencode.json` to route OpenCode requests through the proxy:

```json
{
  "provider": {
    "myprovider": {
      "baseURL": "http://localhost:3000",
      "apiKey": "sk-xxxxx"
    }
  }
}
```

### 3. Convert Raw Traces

Process raw logs into a flattened format suitable for analysis:

```bash
# Single file
python trace/convert.py -i trace/raw_traces/gpt-5-mini-task1.jsonl

# Batch process all files
python trace/convert.py
```

This applies chat templates (Llama-3.1-8B by default) and flattens message history.

### 4. Analyze Cache Hit Rates

Run cache simulation and generate visualization:

```bash
python trace/prefix_analysis.py -i trace/traces/gpt-5-mini-task1.jsonl

# Custom output file
python trace/prefix_analysis.py -i trace/traces/gpt-5-mini-task1.jsonl -o output.png

# Custom pool sizes (in GB)
python trace/prefix_analysis.py -i trace/traces/gpt-5-mini-task1.jsonl --pool-sizes 1 2 4 8 unlimited
```

## How It Works

### Collection Phase
1. Proxy server intercepts OpenAI API requests
2. Captures full request data (system prompt, messages, parameters)
3. Parses SSE streaming responses (content, reasoning, tool calls)
4. Logs everything to `logs.jsonl`

### Conversion Phase
1. Loads HuggingFace tokenizer for prompt formatting
2. Applies chat template to multi-turn conversations
3. Flattens message history into single prompt strings
4. Outputs processed `.jsonl` files

### Analysis Phase
1. Simulates LRU token pool with configurable sizes
2. Tests both prefix and substring matching strategies
3. Tracks cache hits/misses across pool sizes
4. Generates comparison plots

`★ Insight ─────────────────────────────────────`
**Why substring matching matters**: LLM conversations often reuse content in different positions (e.g., code snippets, documentation excerpts). Prefix matching only catches common beginnings, while substring matching can find reusable content anywhere in the prompt.

**Chunk-based substring search**: The implementation divides prompts into chunks for efficient substring matching, trading some precision for faster computation on large trace datasets.
`─────────────────────────────────────────────────`

## Output

The analysis generates:
- Console output: Hit rate statistics for each pool size
- PNG plot: Visual comparison of prefix vs substring performance
- JSON data: Detailed metrics for further analysis

## License

MIT
