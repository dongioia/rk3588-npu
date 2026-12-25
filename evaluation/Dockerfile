# SPDX-License-Identifier: MIT
# The throwaway shell in which the exams execute answers. Build once:
#   docker build -t rk3588-npu-eval evaluation
FROM ubuntu:24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends bc bsdextrautils fd-find file gawk jq openssl \
        perl python-is-python3 python3 ripgrep sudo tree unzip util-linux xxd zip \
 && ln -s /usr/bin/rename.ul /usr/local/bin/rename \
 && ln -s /usr/bin/fdfind /usr/local/bin/fd \
 && rm -rf /var/lib/apt/lists/*
