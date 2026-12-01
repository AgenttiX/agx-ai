FROM ubuntu:24.04
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    gcc libc6-dev clinfo intel-opencl-icd ocl-icd-opencl-dev opencl-headers && rm -rf /var/lib/apt/lists/*
ENV LD_LIBRARY_PATH=/usr/lib/wsl/lib
