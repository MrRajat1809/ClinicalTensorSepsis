FROM python:3.10.13-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp

RUN pip install --no-cache-dir --timeout 60 --retries 10 pip==26.3.1

COPY docker/requirements.txt /package/
RUN pip install --no-cache-dir --timeout 60 --retries 10 --resume-retries 50 -r /package/requirements.txt

COPY pyproject.toml README.md LICENSE /package/
COPY clinicaltensorsepsis /package/clinicaltensorsepsis
RUN pip install --no-cache-dir --no-build-isolation --no-index "/package[test]" && pip check && rm -rf /package

WORKDIR /workspace
COPY src /workspace/src
CMD ["cts", "--help"]
