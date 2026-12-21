# Docker image for the website (webapp/) that uses the saved model
# Build:  docker build -t occupancy-detector .
# Run:    docker run -p 8000:8000 occupancy-detector    then open http://localhost:8000

FROM python:3.13-slim

WORKDIR /app

# Install the libraries first (Docker caches this step if the requirements do not change)
COPY webapp/requirements.txt webapp/requirements.txt
RUN pip install --no-cache-dir -r webapp/requirements.txt

# Copy only what the website needs: the app and the saved model
COPY webapp/ webapp/
COPY models/ models/

EXPOSE 8000
CMD ["python", "webapp/app.py"]
