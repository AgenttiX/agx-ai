FROM ubuntu:26.04
# intel-opencl-icd for Gen 12 and newer (the T550's Iris Xe), intel-opencl-icd-legacy (24.35, Intel's last branch for
# Gen 8-11) for older iGPUs such as the T480's UHD 620 (Gen 9.5).
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    gcc libc6-dev clinfo intel-opencl-icd intel-opencl-icd-legacy ocl-icd-opencl-dev opencl-headers \
    && rm -rf /var/lib/apt/lists/*
ENV LD_LIBRARY_PATH=/usr/lib/wsl/lib
