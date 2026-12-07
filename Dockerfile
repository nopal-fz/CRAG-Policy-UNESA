# Local image built from this checkout. For Ollama on the host:
#   docker build -t crag-unesa .
#   docker run -p 8501:7860 -e OLLAMA_BASE_URL=http://host.docker.internal:11434 crag-unesa
# For Groq instead: -e LLM_PROVIDER=groq -e GROQ_API_KEY=...
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user deploy/requirements-app.txt deploy/requirements-app.txt
RUN pip install --no-cache-dir --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r deploy/requirements-app.txt

COPY --chown=user . .
RUN python deploy/prepare.py

EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
