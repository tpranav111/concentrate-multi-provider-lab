# Concentrate API Exercise

This is a compact but multi-stage exercise of the Concentrate Responses API. The script runs a small workflow across two providers (OpenAI and Anthropic), varying prompts and sampling parameters, and logs every request/response for inspection.

## What the script does

- Uses `openai/gpt-5.2` to draft a backend design.
- Uses `anthropic/claude-opus-4-5` to critique and improve that design.
- Uses `openai/gpt-5.2` again to synthesize a revised version.
- Uses `model: "auto"` with routing to generate a low-cost summary.
- Optionally demonstrates SSE streaming output.

This creates meaningful, repeated interaction with the API and exercises multiple parameters (`temperature`, `top_p`, `max_output_tokens`, `routing`, and multi-turn `input`). The main stages use SSE streaming by default. Optional web search is included and logs source URLs from the response output.

## Setup

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Set your API key (Windows PowerShell):

```powershell
$env:CONCENTRATE_API_KEY = "YOUR_API_KEY"
```

Optional overrides:

- `CONCENTRATE_BASE_URL` (defaults to `https://api.concentrate.ai`)
- `CONCENTRATE_OPENAI_MODEL` (defaults to `openai/gpt-5.2`)
- `CONCENTRATE_ANTHROPIC_MODEL` (defaults to `anthropic/claude-opus-4-5`)

## Run

```bash
python concentrate_exercise.py --run
```

Optional:

- `--task limiter` or `--task idempotency`
- `--stream-demo`
- `--no-stream` (disable streaming for main stages)
- `--debug-sse` (log raw streaming events to JSONL)
- `--no-stream-fallback` (disable fallback to non-streaming if SSE has no output)
- `--temperature 0.3` (override draft/revision/summary temperature)
- `--temp-sweep 0.0,0.3,0.7` (run multiple temperatures; output in subfolders)
- `--web-search` (add a web search stage per task)
- `--web-search-context low|medium|high`
- `--web-search-domains example.com,bbc.com`
- `--list-models` / `--list-providers`

Outputs are saved under `runs/YYYYMMDD_HHMMSS/` as JSON with payloads, responses, and extracted text. A plain-text copy is also written to `runs/YYYYMMDD_HHMMSS/txt/`.

## Notes

- The list-models and list-providers endpoints are called to verify provider availability and warn if a chosen model is not found.
- The workflow is intentionally staged to show cross-provider collaboration and parameter variation.
