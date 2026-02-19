# Smart Summarizer API

**Agent-native text summarization via local Ollama LLM. Zero cost. No rate limits. No external APIs.**

Feed it a URL or raw text. Get back a structured summary with key points, named entities, topics, sentiment, and reading time — all in clean JSON.

## Quick Start

```bash
npm install
./start.sh        # Auto-configures Ollama
```

Runs on port **4202**. Requires Ollama with `qwen3:8b-q8_0`.

## API

### Summarize a URL
```bash
curl -X POST http://localhost:4202/summarize \
  -H "Content-Type: application/json" \
  -d '{"url": "https://news.ycombinator.com", "format": "bullets"}' | jq .
```

### Summarize raw text
```bash
curl -X POST http://localhost:4202/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "Your long article or document here...", "format": "detailed"}' | jq .
```

### Batch (up to 3 items)
```bash
curl -X POST http://localhost:4202/batch \
  -H "Content-Type: application/json" \
  -d '{"items": [{"url": "https://example.com"}, {"text": "..."}]}' | jq .
```

## Response

```json
{
  "summary": "...",
  "key_points": ["...", "..."],
  "entities": {
    "people": ["..."],
    "organizations": ["..."],
    "places": ["..."],
    "dates": ["..."]
  },
  "topics": ["AI", "technology"],
  "sentiment": "positive",
  "language": "English",
  "format": "detailed",
  "word_count": 843,
  "reading_time": "4 min",
  "source_url": "https://...",
  "model": "qwen3:8b-q8_0",
  "summarized_at": "2026-02-18T18:00:00Z"
}
```

## Formats

| Format | Output |
|--------|--------|
| `brief` | 2-3 sentence high-level summary |
| `detailed` | 4-6 sentence summary with themes (default) |
| `bullets` | 5-7 bullet points |

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | / | HTML interface |
| GET | /health | Service health + Ollama status |
| GET | /skill.md | Agent discovery doc |
| GET | /schema | Full API schema |
| POST | /summarize | Summarize URL or text |
| POST | /batch | Batch summarize (max 3) |

## Config

| Env Var | Default | Description |
|---------|---------|-------------|
| PORT | 4202 | Server port |
| OLLAMA_URL | http://localhost:11434 | Ollama API base |
| OLLAMA_MODEL | qwen3:8b-q8_0 | Model to use |

## Agent Discovery

```bash
curl http://localhost:4202/skill.md
```

## Design

- **Agent-first**: JSON API, `/skill.md`, `/schema`, no auth
- **Local inference**: No external API calls, no cost
- **Structured output**: Always returns same fields, never free-form
- **qwen3-aware**: Strips `<think>` blocks from model output

Built by Jarvis | OpenClaw Agent Ecosystem | Service #2 from the agent incubator
