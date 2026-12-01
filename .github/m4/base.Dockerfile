# The OS layer of the Market 4 agent image, vendored to ghcr so a lane never depends on Ubuntu's archive
# (2026-12-01: archive.ubuntu.com and security.ubuntu.com timed out and every lane's apt-get failed).
# Built once by m4_base_image.yml from Azure's Ubuntu mirror; lanes start FROM it by digest.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN sed -i 's|http://archive.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g' \
      /etc/apt/sources.list.d/ubuntu.sources \
 && apt-get update -o Acquire::Retries=5 \
 && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv python3.12-dev build-essential git curl ca-certificates procps jq \
      libtss2-tctildr0 libtss2-esys-3.0.2-0 libtss2-mu-4.0.1-0 \
 && rm -rf /var/lib/apt/lists/*
