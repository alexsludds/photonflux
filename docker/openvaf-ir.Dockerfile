# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# Linux x86_64 build of `openvaf-ir` — the cdaunt OpenVAF fork: bosdi's
# Verilog-A front end (--dump-json) and a BSIM4-correct OSDI compiler. Keep
# OPENVAF_REF in step with scripts/build-openvaf.sh. It has no released binary and
# needs Rust + LLVM 18, so it is built once and attached to the `openvaf-ir`
# GitHub release, which the main Dockerfile downloads. Rebuild it with the
# command below and upload dist/openvaf-ir-linux-x86_64 to that release:
#
#   docker build -f docker/openvaf-ir.Dockerfile --target out --output dist .
# ---------------------------------------------------------------------------

ARG LLVM_VER=18
ARG OPENVAF_REPO=https://github.com/cdaunt/OpenVAF
ARG OPENVAF_REF=89a1f798c0768f30743ef7e9bf6cca6eebd24307

FROM rust:1-bookworm AS ovbuild
ARG LLVM_VER
ARG OPENVAF_REPO
ARG OPENVAF_REF
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates lsb-release wget gnupg software-properties-common \
        cmake zlib1g-dev libzstd-dev libffi-dev libncurses-dev libxml2-dev \
    && rm -rf /var/lib/apt/lists/*
# LLVM 18 from the official apt.llvm.org repo (bookworm ships 16 by default).
RUN curl -fsSL https://apt.llvm.org/llvm.sh -o /tmp/llvm.sh \
    && chmod +x /tmp/llvm.sh && /tmp/llvm.sh ${LLVM_VER} \
    && apt-get update && apt-get install -y --no-install-recommends \
        llvm-${LLVM_VER}-dev libclang-${LLVM_VER}-dev clang-${LLVM_VER} libpolly-${LLVM_VER}-dev \
    && rm -rf /var/lib/apt/lists/*
# openvaf/target/build.rs shells out to unversioned `clang` and `llvm-lib`
# (it builds the Windows UCRT import libs on every host).
ENV PATH=/usr/lib/llvm-${LLVM_VER}/bin:$PATH
RUN git init -q /src/openvaf && cd /src/openvaf \
    && git fetch -q --depth 1 ${OPENVAF_REPO} ${OPENVAF_REF} && git checkout -q FETCH_HEAD
WORKDIR /src/openvaf
# Static LLVM link so openvaf-ir is self-contained and the runtime image needs
# no libLLVM: the fork pins llvm-sys to `prefer-dynamic`, so flip it to
# `force-static` (the smoke stage fails if libLLVM is still a dependency).
RUN grep -rl --include=Cargo.toml '"prefer-dynamic"' . | xargs -r sed -i 's/"prefer-dynamic"/"force-static"/' \
    && LLVM_SYS_181_PREFIX=/usr/lib/llvm-${LLVM_VER} \
    cargo build --release -p openvaf-driver --bin openvaf-r --features llvm${LLVM_VER} \
    && cp target/release/openvaf-r /openvaf-ir \
    && git rev-parse HEAD > /openvaf-ir.commit

# Smoke test: the binary must resolve every shared lib inside the same slim
# base + apt libs the runtime image (../Dockerfile) installs.
FROM python:3.12-slim AS smoke
RUN apt-get update && apt-get install -y --no-install-recommends \
        libstdc++6 zlib1g libzstd1 libtinfo6 libxml2 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ovbuild /openvaf-ir /usr/local/bin/openvaf-ir
RUN ldd /usr/local/bin/openvaf-ir && ! ldd /usr/local/bin/openvaf-ir | grep -q 'not found'
# ...and must emit the --dump-json MIR bosdi lowers Verilog-A from.
RUN printf '%s\n' '`include "disciplines.vams"' 'module probe(a, b);' \
        '  inout a, b;' '  electrical a, b;' '  analog I(a, b) <+ V(a, b);' \
        'endmodule' > /tmp/probe.va \
    && openvaf-ir --dump-json /tmp/probe.va | grep -q '"schema_version": 1'

FROM scratch AS out
COPY --from=smoke /usr/local/bin/openvaf-ir /openvaf-ir-linux-x86_64
COPY --from=ovbuild /openvaf-ir.commit /openvaf-ir.commit
