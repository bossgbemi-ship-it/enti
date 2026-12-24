FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# To switch on more senses: docker build --build-arg EXTRAS="[stems,lyrics,words]" .
ARG EXTRAS=""
RUN pip install --no-cache-dir ".${EXTRAS}"
ENV ENTI_HOME=/data ENTI_HOST=0.0.0.0 NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/mpl
VOLUME /data
EXPOSE 8000
CMD ["enti", "serve"]
