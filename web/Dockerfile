# Cần chạy `python web/build_assets.py` trước khi build (assets/ chứa trọng số, không có trên git).
#   docker build -t dentex-demo web
#   docker run --rm -p 8000:8000 dentex-demo
FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir "fastapi>=0.110" "uvicorn>=0.29" "pydantic>=2" numpy pillow opencv-python-headless

COPY app.py dataset_index.py ./
COPY model_code ./model_code
COPY static ./static
COPY assets ./assets

RUN useradd --create-home demo
USER demo
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
