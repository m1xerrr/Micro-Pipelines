# Micro Pipelines

Portable AI micro-pipelines. This is intentionally not an end-to-end product: it is a self-contained set of native tool-calling implementations plus the minimal infrastructure they need to run in another project.

## Pipelines

- `micro_pipelines/html/html_tool.py`
  - `GenerateHtmlTool`
  - Tool name: `generate_html`
  - Turns a `data_handle` plus a visualization request into sandbox-friendly self-contained HTML.
- `micro_pipelines/file_analysis/media_pipeline.py`
  - `MediaAnalysisPipeline`
  - Tool name: `analyze_media`
  - Analyzes supplied image/media URLs with a multimodal model.
- `micro_pipelines/external_data/web_search_pipeline.py`
  - `WebSearchPipeline`
  - Tool name: `web_search`
  - Runs iterative Tavily search and asks an LLM whether the gathered snippets are sufficient.
- `micro_pipelines/infrastructure/`
  - Minimal config, logging, IDs, LLM helpers, and tool result/error/context types.

## Usage

Install the runtime dependencies first:

```bash
pip install -r requirements.txt
```

```python
from micro_pipelines.html import GenerateHtmlTool
from micro_pipelines.infrastructure.tool_types import ToolContext

context = ToolContext(data_store={
    "data_123e4567-e89b-12d3-a456-426614174000": [{"month": "Jan", "revenue": 1200}],
})

result = await GenerateHtmlTool().run({
    "description": "Show revenue by month as a bar chart",
    "data_handle": "data_123e4567-e89b-12d3-a456-426614174000",
}, context)
```

The other pipelines follow the same shape:

```python
await MediaAnalysisPipeline().run({
    "request": "Extract visible numbers from these screenshots",
    "media_urls": ["https://example.com/screenshot.png"],
}, context)

await WebSearchPipeline().run({
    "request": "Find recent public information about ...",
}, context)
```

## Environment

The infrastructure reads `MICRO_PIPELINES_*` environment variables.

```env
MICRO_PIPELINES_OPENROUTER_API_KEY=
MICRO_PIPELINES_TAVILY_API_KEY=
MICRO_PIPELINES_OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
MICRO_PIPELINES_HTML_MODEL=minimax/minimax-m2.7
MICRO_PIPELINES_WEB_SEARCH_MODEL=minimax/minimax-m2.7
MICRO_PIPELINES_MEDIA_MODEL=google/gemini-3.1-flash-lite
```
