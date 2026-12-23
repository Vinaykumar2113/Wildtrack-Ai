FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY wildtrack ./wildtrack
COPY model ./model
RUN useradd --create-home appuser && mkdir /data && chown appuser /data
USER appuser
ENV WILDTRACK_DB=/data/sightings.db
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "wildtrack.app:app", "--host", "0.0.0.0", "--port", "8000"]
