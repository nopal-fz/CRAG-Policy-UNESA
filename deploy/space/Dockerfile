# Hugging Face Space image. The Space repo only holds this file and README.md;
# the code is cloned from GitHub at the commit written in by .github/workflows/deploy-space.yml.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Spaces run containers as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user

ARG REPO=https://github.com/nopal-fz/CRAG-Policy-UNESA.git
ARG COMMIT=main
RUN git clone "$REPO" app && git -C app checkout "$COMMIT"
WORKDIR /home/user/app

RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r deploy/requirements-app.txt
RUN python deploy/prepare.py

ENV LLM_PROVIDER=groq \
    MAX_QUESTIONS_PER_SESSION=15
EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
