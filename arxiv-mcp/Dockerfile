# arXiv MCP server (https://github.com/blazickjp/arxiv-mcp-server)
#
# The upstream Dockerfile does not include the PDF support, which is needed for older papers without an HTML version.
# The "pro" extra (local semantic search) is not installed, as it requires sentence-transformers.
FROM ghcr.io/astral-sh/uv:python3.14-trixie-slim

ENV PYTHONUNBUFFERED=1

ARG ARXIV_MCP_VERSION=0.8.2
RUN uv pip install --system --no-cache --compile-bytecode "arxiv-mcp-server[pdf]==${ARXIV_MCP_VERSION}"

EXPOSE 8000
CMD ["arxiv-mcp-server", "--storage-path", "/papers"]
