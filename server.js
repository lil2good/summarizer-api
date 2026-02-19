/**
 * Smart Summarizer API — Agent-Native Service
 *
 * Accepts a URL or raw text, summarizes with Ollama (qwen3:8b), returns
 * structured JSON. Zero cost, no external APIs — fully local inference.
 *
 * Endpoints:
 *   GET  /health        — Service health + model status
 *   GET  /skill.md      — Agent discovery doc
 *   GET  /schema        — Request/response schema
 *   POST /summarize     — Summarize URL or text
 *   POST /batch         — Summarize up to 3 items simultaneously
 *   GET  /              — HTML interface
 */

const express = require('express');
const cors = require('cors');
const helmet = require('helmet');

const app = express();
const PORT = process.env.PORT || 4202;
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://localhost:11434';
const MODEL = process.env.OLLAMA_MODEL || 'qwen3:8b-q8_0';

app.use(cors());
app.use(helmet({
  contentSecurityPolicy: {
    directives: {
      defaultSrc: ["'self'"],
      scriptSrc:  ["'self'", "'unsafe-inline'"],
      styleSrc:   ["'self'", "'unsafe-inline'"],
    },
  },
}));
app.use(express.json({ limit: '2mb' }));

// ─── Helpers ──────────────────────────────────────────────────────────────────

/**
 * Fetch and extract readable text from a URL.
 * Strips HTML tags, collapses whitespace, returns plain text.
 */
async function fetchUrl(url) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { 'User-Agent': 'SummarizerBot/1.0 (agent-native summarizer; +http://localhost:4202/skill.md)' },
    });
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
    const ct = res.headers.get('content-type') || '';
    if (!ct.includes('text')) throw new Error(`Non-text content type: ${ct}`);
    const html = await res.text();
    return extractText(html);
  } finally {
    clearTimeout(timeout);
  }
}

/**
 * Extract readable text from HTML by stripping tags.
 * Removes scripts, styles, nav, footer etc. first.
 */
function extractText(html) {
  // Remove script, style, nav, footer, header elements
  let text = html
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<nav[\s\S]*?<\/nav>/gi, ' ')
    .replace(/<footer[\s\S]*?<\/footer>/gi, ' ')
    .replace(/<header[\s\S]*?<\/header>/gi, ' ')
    .replace(/<aside[\s\S]*?<\/aside>/gi, ' ')
    // Decode common HTML entities
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&nbsp;/g, ' ')
    // Strip remaining tags
    .replace(/<[^>]+>/g, ' ')
    // Collapse whitespace
    .replace(/\s+/g, ' ')
    .trim();

  // Truncate to ~12000 chars to keep context manageable
  if (text.length > 12000) {
    text = text.slice(0, 12000) + '... [truncated]';
  }
  return text;
}

function wordCount(text) {
  return text.trim().split(/\s+/).filter(Boolean).length;
}

function readingTime(words) {
  const mins = Math.ceil(words / 238); // average reading speed
  return mins === 1 ? '1 min' : `${mins} min`;
}

/**
 * Call Ollama chat completion and return the response text.
 */
async function ollamaChat(messages, options = {}) {
  const res = await fetch(`${OLLAMA_URL}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: MODEL,
      messages,
      stream: false,
      options: {
        temperature: 0.3,
        num_predict: options.maxTokens || 1024,
        ...options.ollamaOptions,
      },
    }),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(`Ollama error ${res.status}: ${err}`);
  }
  const data = await res.json();
  return data.message?.content || '';
}

/**
 * Core summarization logic. Returns structured summary object.
 */
async function summarize(text, format = 'detailed', sourceUrl = null) {
  const wc = wordCount(text);
  const rt = readingTime(wc);

  // Build the prompt based on format
  const formatInstructions = {
    brief: 'Write a 2-3 sentence summary covering only the most important point.',
    detailed: 'Write a 4-6 sentence summary covering the main themes, key arguments, and conclusions.',
    bullets: 'Write 5-7 bullet points (start each with "- ") covering the main ideas.',
  }[format] || 'Write a 4-6 sentence summary.';

  const systemPrompt = `You are a precise, neutral content summarizer. Extract key information from text and return ONLY a valid JSON object. No markdown fences, no explanations outside the JSON.

Required JSON format:
{
  "summary": "<summary text>",
  "key_points": ["<point 1>", "<point 2>", "<point 3>", ...],
  "entities": {
    "people": ["<name>", ...],
    "organizations": ["<org>", ...],
    "places": ["<place>", ...],
    "dates": ["<date>", ...]
  },
  "topics": ["<topic 1>", "<topic 2>", ...],
  "sentiment": "positive" | "negative" | "neutral" | "mixed",
  "language": "<detected language, e.g. English>"
}

Rules:
- summary: ${formatInstructions}
- key_points: 3-7 most important facts or ideas (short, specific)
- entities: only include if actually mentioned; empty arrays if none
- topics: 2-5 subject areas this content covers
- sentiment: overall tone of the content
- language: detected input language
- Return ONLY the JSON object, nothing else`;

  const userMsg = `Summarize this content:\n\n${text}`;

  const raw = await ollamaChat([
    { role: 'system', content: systemPrompt },
    { role: 'user',   content: userMsg },
  ], { maxTokens: 1200 });

  // Parse the JSON response
  let parsed;
  try {
    // Handle <think>...</think> blocks from qwen3
    const cleaned = raw.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
    const jsonMatch = cleaned.match(/\{[\s\S]*\}/);
    if (!jsonMatch) throw new Error('No JSON in response');
    parsed = JSON.parse(jsonMatch[0]);
  } catch (e) {
    throw new Error(`Failed to parse model response: ${e.message}. Raw: ${raw.slice(0, 300)}`);
  }

  return {
    summary:     parsed.summary     || '',
    key_points:  Array.isArray(parsed.key_points)  ? parsed.key_points  : [],
    entities:    parsed.entities    || { people: [], organizations: [], places: [], dates: [] },
    topics:      Array.isArray(parsed.topics)       ? parsed.topics      : [],
    sentiment:   parsed.sentiment   || 'neutral',
    language:    parsed.language    || 'English',
    format,
    word_count:  wc,
    reading_time: rt,
    source_url:  sourceUrl || null,
    model:       MODEL,
    summarized_at: new Date().toISOString(),
  };
}

// ─── Health ───────────────────────────────────────────────────────────────────

app.get('/health', async (req, res) => {
  let ollamaOk = false;
  try {
    const r = await fetch(`${OLLAMA_URL}/api/tags`);
    ollamaOk = r.ok;
  } catch {}

  res.json({
    status:     ollamaOk ? 'ok' : 'degraded',
    service:    'summarizer-api',
    version:    '1.0.0',
    timestamp:  new Date().toISOString(),
    model:      MODEL,
    ollama:     { url: OLLAMA_URL, reachable: ollamaOk },
    formats:    ['brief', 'detailed', 'bullets'],
    capabilities: ['url-fetch', 'text-summarize', 'entity-extraction', 'sentiment-analysis'],
  });
});

// ─── Schema ───────────────────────────────────────────────────────────────────

app.get('/schema', (req, res) => {
  res.json({
    service: 'Smart Summarizer API',
    version: '1.0.0',
    endpoints: {
      summarize: {
        method: 'POST',
        path: '/summarize',
        description: 'Summarize a URL or raw text using local LLM inference',
        request: {
          url:    'string (optional) — URL to fetch and summarize',
          text:   'string (optional) — Raw text to summarize (url takes precedence)',
          format: '"brief" | "detailed" | "bullets" — default: "detailed"',
        },
        response: {
          summary:      'string — Generated summary',
          key_points:   'string[] — 3-7 key findings',
          entities:     '{ people, organizations, places, dates } — Named entities',
          topics:       'string[] — Subject areas covered',
          sentiment:    '"positive" | "negative" | "neutral" | "mixed"',
          language:     'string — Detected language',
          format:       'string — Format used',
          word_count:   'number — Source text word count',
          reading_time: 'string — Estimated reading time',
          source_url:   'string | null — URL if provided',
          model:        'string — Ollama model used',
          summarized_at: 'ISO 8601 timestamp',
        },
      },
      batch: {
        method: 'POST',
        path: '/batch',
        description: 'Summarize up to 3 items simultaneously',
        request: {
          items: 'Array of { url?, text?, format? } — max 3',
        },
        response: {
          results:      'SummaryResult[] — In same order as input',
          total:        'number',
          completed_at: 'ISO 8601 timestamp',
        },
      },
    },
  });
});

// ─── Skill.md ─────────────────────────────────────────────────────────────────

app.get('/skill.md', (req, res) => {
  res.type('text/plain');
  res.send(`# Smart Summarizer API — Skill Documentation

## What I Do
I summarize URLs and text using local LLM inference (Ollama + qwen3:8b).
No external API calls. No cost. No rate limits (beyond local GPU).

I extract: summary, key points, named entities (people/orgs/places/dates),
topics, sentiment, language, word count, and estimated reading time.

## Base URL
http://localhost:4202

## Quick Start

### Summarize a URL:
\`\`\`bash
curl -s -X POST http://localhost:4202/summarize \\
  -H "Content-Type: application/json" \\
  -d '{"url": "https://news.ycombinator.com", "format": "bullets"}' | jq .
\`\`\`

### Summarize raw text:
\`\`\`bash
curl -s -X POST http://localhost:4202/summarize \\
  -H "Content-Type: application/json" \\
  -d '{"text": "Your long text here...", "format": "brief"}' | jq .
\`\`\`

### Batch (up to 3):
\`\`\`bash
curl -s -X POST http://localhost:4202/batch \\
  -H "Content-Type: application/json" \\
  -d '{"items": [{"url": "https://example.com"}, {"text": "..."}]}' | jq .
\`\`\`

## Response Fields

| Field | Type | Description |
|-------|------|-------------|
| summary | string | Generated summary text |
| key_points | string[] | 3-7 key findings |
| entities | object | people, organizations, places, dates |
| topics | string[] | Subject areas |
| sentiment | string | positive / negative / neutral / mixed |
| language | string | Detected language |
| word_count | number | Source word count |
| reading_time | string | e.g. "4 min" |
| model | string | Ollama model used |

## Formats

| Format | Description |
|--------|-------------|
| brief | 2-3 sentence high-level summary |
| detailed | 4-6 sentence summary with main themes (default) |
| bullets | 5-7 bullet points covering main ideas |

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | /health | Service health + model status |
| GET | /skill.md | This document |
| GET | /schema | Full API schema |
| POST | /summarize | Summarize URL or text |
| POST | /batch | Batch summarize (max 3) |
| GET | / | HTML interface |

## Notes
- Runs fully offline — uses local Ollama (qwen3:8b-q8_0)
- URL fetch timeout: 15 seconds
- Text limit: ~12,000 characters (longer text is truncated)
- qwen3 uses <think>...</think> blocks internally — these are stripped from output
`);
});

// ─── POST /summarize ──────────────────────────────────────────────────────────

app.post('/summarize', async (req, res) => {
  const { url, text, format = 'detailed' } = req.body || {};

  if (!url && !text) {
    return res.status(400).json({ error: 'Either "url" or "text" is required' });
  }
  if (!['brief', 'detailed', 'bullets'].includes(format)) {
    return res.status(400).json({ error: 'format must be "brief", "detailed", or "bullets"' });
  }

  try {
    let sourceText = text;
    let sourceUrl = null;

    if (url) {
      try {
        new URL(url); // validate URL
      } catch {
        return res.status(400).json({ error: 'Invalid URL' });
      }
      sourceText = await fetchUrl(url);
      sourceUrl = url;
    }

    if (!sourceText || sourceText.trim().length < 20) {
      return res.status(400).json({ error: 'Text is too short to summarize (minimum 20 characters)' });
    }

    const result = await summarize(sourceText, format, sourceUrl);
    res.json(result);
  } catch (err) {
    console.error('[/summarize] Error:', err.message);
    res.status(500).json({ error: err.message });
  }
});

// ─── POST /batch ──────────────────────────────────────────────────────────────

app.post('/batch', async (req, res) => {
  const { items } = req.body || {};

  if (!Array.isArray(items) || items.length === 0) {
    return res.status(400).json({ error: 'items must be a non-empty array' });
  }
  if (items.length > 3) {
    return res.status(400).json({ error: 'Maximum 3 items per batch request' });
  }

  const results = await Promise.all(
    items.map(async (item, i) => {
      try {
        const { url, text, format = 'detailed' } = item;
        if (!url && !text) return { index: i, error: 'Either url or text is required' };

        let sourceText = text;
        let sourceUrl = null;
        if (url) {
          sourceText = await fetchUrl(url);
          sourceUrl = url;
        }
        if (!sourceText || sourceText.trim().length < 20) {
          return { index: i, error: 'Text too short' };
        }
        return { index: i, ...(await summarize(sourceText, format, sourceUrl)) };
      } catch (err) {
        return { index: i, error: err.message };
      }
    })
  );

  res.json({ results, total: results.length, completed_at: new Date().toISOString() });
});

// ─── GET / — HTML frontend ────────────────────────────────────────────────────

app.get('/', (req, res) => {
  res.send(`<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Smart Summarizer</title>
  <style>
    *{box-sizing:border-box;margin:0;padding:0}
    body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#0a0a0f;color:#e2e8f0;min-height:100vh}
    .container{max-width:820px;margin:0 auto;padding:2rem 1rem}
    header{text-align:center;margin-bottom:2.5rem}
    header h1{font-size:2rem;font-weight:700;color:#818cf8;letter-spacing:-0.02em}
    header p{color:#94a3b8;margin-top:0.5rem;font-size:0.95rem}
    .badge{display:inline-block;background:#1e293b;border:1px solid #334155;border-radius:9999px;padding:0.25rem 0.75rem;font-size:0.75rem;color:#94a3b8;margin:0.25rem}
    .card{background:#111827;border:1px solid #1e293b;border-radius:0.75rem;padding:1.5rem;margin-bottom:1.5rem}
    .card h2{font-size:1rem;font-weight:600;color:#f1f5f9;margin-bottom:1rem}
    .tabs{display:flex;gap:0.5rem;margin-bottom:1rem}
    .tab{background:#1e293b;border:1px solid #334155;border-radius:0.4rem;padding:0.4rem 0.9rem;font-size:0.82rem;color:#94a3b8;cursor:pointer;transition:all 0.15s}
    .tab.active{background:#3730a3;border-color:#4f46e5;color:#fff}
    input[type=url],textarea{width:100%;background:#0a0a0f;border:1px solid #334155;border-radius:0.5rem;color:#e2e8f0;padding:0.75rem;font-size:0.9rem;outline:none;transition:border-color 0.2s;font-family:inherit}
    textarea{resize:vertical;min-height:120px}
    input[type=url]:focus,textarea:focus{border-color:#818cf8}
    .controls{display:flex;gap:0.75rem;align-items:center;margin-top:0.75rem;flex-wrap:wrap}
    select{background:#1e293b;border:1px solid #334155;border-radius:0.4rem;color:#e2e8f0;padding:0.45rem 0.75rem;font-size:0.85rem;outline:none;cursor:pointer}
    button{background:#4f46e5;color:#fff;border:none;border-radius:0.5rem;padding:0.65rem 1.5rem;font-size:0.9rem;font-weight:600;cursor:pointer;transition:background 0.2s}
    button:hover{background:#4338ca}
    button:disabled{background:#4b5563;cursor:not-allowed}
    label{font-size:0.8rem;color:#64748b;display:block;margin-bottom:0.4rem;font-weight:500}
    #result{margin-top:1.5rem;display:none}
    .sentiment-badge{display:inline-block;padding:0.2rem 0.65rem;border-radius:9999px;font-size:0.75rem;font-weight:600;letter-spacing:0.04em;text-transform:uppercase}
    .sentiment-positive{background:#14532d;color:#4ade80}
    .sentiment-negative{background:#450a0a;color:#f87171}
    .sentiment-neutral{background:#1e293b;color:#94a3b8}
    .sentiment-mixed{background:#431407;color:#fb923c}
    .summary-text{color:#e2e8f0;line-height:1.7;font-size:0.95rem;margin:0.75rem 0}
    .section-label{font-size:0.75rem;color:#64748b;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;margin-top:1rem}
    .key-points{list-style:none}
    .key-points li{color:#94a3b8;font-size:0.88rem;padding:0.3rem 0 0.3rem 1.1rem;position:relative;line-height:1.5}
    .key-points li::before{content:'→';position:absolute;left:0;color:#818cf8}
    .tags{display:flex;flex-wrap:wrap;gap:0.4rem;margin-top:0.4rem}
    .tag{background:#1e293b;border:1px solid #2d3748;border-radius:0.3rem;padding:0.15rem 0.5rem;font-size:0.75rem;color:#94a3b8}
    .entities-grid{display:grid;grid-template-columns:1fr 1fr;gap:0.5rem;margin-top:0.4rem}
    .entity-group{background:#0a0a0f;border:1px solid #1e293b;border-radius:0.4rem;padding:0.5rem 0.75rem}
    .entity-group-label{font-size:0.7rem;color:#4f46e5;font-weight:600;text-transform:uppercase;margin-bottom:0.3rem}
    .entity-group-items{color:#94a3b8;font-size:0.8rem}
    .meta-row{display:flex;gap:1.5rem;flex-wrap:wrap;margin-top:1rem;padding-top:0.75rem;border-top:1px solid #1e293b}
    .meta-item{display:flex;flex-direction:column;gap:0.15rem}
    .meta-key{font-size:0.7rem;color:#475569;text-transform:uppercase;font-weight:600}
    .meta-val{font-size:0.85rem;color:#94a3b8}
    .loading{display:flex;align-items:center;gap:0.5rem;color:#94a3b8;font-size:0.9rem}
    .spinner{width:16px;height:16px;border:2px solid #334155;border-top-color:#818cf8;border-radius:50%;animation:spin 0.8s linear infinite}
    @keyframes spin{to{transform:rotate(360deg)}}
    .api-hint code{font-family:'Menlo','Monaco',monospace;font-size:0.8rem;color:#a5f3fc}
    .input-section{display:none}
    .input-section.active{display:block}
  </style>
</head>
<body>
<div class="container">
  <header>
    <h1>📝 Smart Summarizer</h1>
    <p>Agent-native text summarization via local LLM — zero cost, no rate limits</p>
    <div style="margin-top:0.75rem">
      <span class="badge">Ollama / qwen3:8b</span>
      <span class="badge">Local Inference</span>
      <span class="badge">Entity Extraction</span>
      <span class="badge">Free</span>
    </div>
  </header>

  <div class="card">
    <h2>Summarize</h2>
    <div class="tabs">
      <div class="tab active" onclick="switchTab('url')">🔗 URL</div>
      <div class="tab" onclick="switchTab('text')">📄 Text</div>
    </div>

    <div id="url-section" class="input-section active">
      <label for="url-input">Page URL</label>
      <input type="url" id="url-input" placeholder="https://example.com/article">
    </div>
    <div id="text-section" class="input-section">
      <label for="text-input">Raw text</label>
      <textarea id="text-input" placeholder="Paste your text here..."></textarea>
    </div>

    <div class="controls">
      <select id="format">
        <option value="detailed">Detailed (default)</option>
        <option value="brief">Brief (2-3 sentences)</option>
        <option value="bullets">Bullet points</option>
      </select>
      <button onclick="doSummarize()">Summarize</button>
      <span id="loading" style="display:none" class="loading">
        <div class="spinner"></div>
        Running local inference...
      </span>
    </div>

    <div id="result">
      <div style="display:flex;align-items:center;gap:0.75rem;margin-top:1.25rem">
        <div id="sentiment-badge" class="sentiment-badge"></div>
        <div style="color:#475569;font-size:0.8rem" id="meta-brief"></div>
      </div>

      <div class="summary-text" id="summary-text"></div>

      <div id="kp-section">
        <div class="section-label">Key Points</div>
        <ul id="key-points" class="key-points"></ul>
      </div>

      <div id="topics-section">
        <div class="section-label">Topics</div>
        <div id="topics" class="tags"></div>
      </div>

      <div id="entities-section">
        <div class="section-label">Entities</div>
        <div id="entities" class="entities-grid"></div>
      </div>

      <div class="meta-row" id="meta-row"></div>
    </div>
  </div>

  <div class="card">
    <h2>Agent API</h2>
    <div style="background:#0f172a;border:1px solid #1e293b;border-radius:0.5rem;padding:1rem">
      <code># Summarize a URL<br>
curl -X POST http://localhost:4202/summarize \\ <br>
&nbsp;&nbsp;-H "Content-Type: application/json" \\ <br>
&nbsp;&nbsp;-d '{"url": "https://...", "format": "bullets"}' | jq .</code>
    </div>
    <div style="margin-top:0.75rem;display:flex;gap:1rem;flex-wrap:wrap">
      <a href="/skill.md" style="color:#818cf8;font-size:0.85rem">📄 /skill.md</a>
      <a href="/schema" style="color:#818cf8;font-size:0.85rem">📋 /schema</a>
      <a href="/health" style="color:#818cf8;font-size:0.85rem">❤️ /health</a>
    </div>
  </div>
</div>

<script>
  let activeTab = 'url';

  function switchTab(tab) {
    activeTab = tab;
    document.querySelectorAll('.tab').forEach((t,i) => t.classList.toggle('active', ['url','text'][i] === tab));
    document.getElementById('url-section').classList.toggle('active', tab === 'url');
    document.getElementById('text-section').classList.toggle('active', tab === 'text');
  }

  async function doSummarize() {
    const format = document.getElementById('format').value;
    const body = activeTab === 'url'
      ? { url: document.getElementById('url-input').value.trim(), format }
      : { text: document.getElementById('text-input').value.trim(), format };

    if (!body.url && !body.text) return;

    document.getElementById('result').style.display = 'none';
    document.getElementById('loading').style.display = 'flex';
    document.querySelector('button').disabled = true;

    try {
      const res = await fetch('/summarize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      const d = await res.json();
      if (d.error) throw new Error(d.error);
      renderResult(d);
    } catch (err) {
      alert('Error: ' + err.message);
    } finally {
      document.getElementById('loading').style.display = 'none';
      document.querySelector('button').disabled = false;
    }
  }

  function renderResult(d) {
    const sb = document.getElementById('sentiment-badge');
    sb.textContent = d.sentiment || 'neutral';
    sb.className = 'sentiment-badge sentiment-' + (d.sentiment || 'neutral');

    document.getElementById('meta-brief').textContent =
      [d.word_count && d.word_count + ' words', d.reading_time && d.reading_time + ' read', d.language]
        .filter(Boolean).join(' · ');

    document.getElementById('summary-text').textContent = d.summary || '';

    const kp = document.getElementById('key-points');
    if (d.key_points?.length) {
      kp.innerHTML = d.key_points.map(p => '<li>' + escHtml(p) + '</li>').join('');
      document.getElementById('kp-section').style.display = 'block';
    } else {
      document.getElementById('kp-section').style.display = 'none';
    }

    const topics = document.getElementById('topics');
    if (d.topics?.length) {
      topics.innerHTML = d.topics.map(t => '<span class="tag">' + escHtml(t) + '</span>').join('');
      document.getElementById('topics-section').style.display = 'block';
    } else {
      document.getElementById('topics-section').style.display = 'none';
    }

    const ents = d.entities || {};
    const entDiv = document.getElementById('entities');
    const groups = [
      { key: 'people', label: 'People' },
      { key: 'organizations', label: 'Organizations' },
      { key: 'places', label: 'Places' },
      { key: 'dates', label: 'Dates' },
    ].filter(g => ents[g.key]?.length);

    if (groups.length) {
      entDiv.innerHTML = groups.map(g =>
        '<div class="entity-group"><div class="entity-group-label">' + g.label + '</div>' +
        '<div class="entity-group-items">' + ents[g.key].map(escHtml).join(', ') + '</div></div>'
      ).join('');
      document.getElementById('entities-section').style.display = 'block';
    } else {
      document.getElementById('entities-section').style.display = 'none';
    }

    const mr = document.getElementById('meta-row');
    mr.innerHTML = [
      d.model && ['Model', d.model],
      d.format && ['Format', d.format],
      d.summarized_at && ['Summarized', new Date(d.summarized_at).toLocaleTimeString()],
      d.source_url && ['Source', '<a href="' + escHtml(d.source_url) + '" target="_blank" style="color:#60a5fa;font-size:0.85rem">link</a>'],
    ].filter(Boolean).map(([k,v]) =>
      '<div class="meta-item"><span class="meta-key">' + k + '</span><span class="meta-val">' + v + '</span></div>'
    ).join('');

    document.getElementById('result').style.display = 'block';
  }

  function escHtml(s) {
    return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
  }

  document.addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) doSummarize();
  });
</script>
</body>
</html>`);
});

// ─── Start ────────────────────────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log(`[summarizer] Running on http://localhost:${PORT}`);
  console.log(`[summarizer] Model: ${MODEL} via ${OLLAMA_URL}`);
  console.log(`[summarizer] Agent discovery: http://localhost:${PORT}/skill.md`);
});
