FROM mirror.gcr.io/library/python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "from torchvision.models import mobilenet_v2, MobileNet_V2_Weights as W; mobilenet_v2(weights=W.DEFAULT)"
COPY main.py .
COPY index.html .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]