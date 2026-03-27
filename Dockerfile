FROM python:3.9-slim

WORKDIR /app

# Copy files
COPY requirements.txt .
COPY app.py .
COPY index.html .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose port
EXPOSE 7860

# Run app
CMD ["python", "app.py"]
