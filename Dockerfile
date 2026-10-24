# syntax=docker/dockerfile:1
# One image holds both sides: the Python environment launches its own JVM (one per env) through
# py4j.launch_gateway, so there is no separate simulator service to connect to.
#
#   docker compose build
#   docker compose run --rm marl                                  # tier-0 validation
#   docker compose run --rm marl python -m validation.invariants  # any command, run in marl/

# ---- Stage 1: build the GPUCloudSim gym jar (Java 21) ----
FROM maven:3.9.9-eclipse-temurin-21 AS java-build
WORKDIR /build
# The reactor needs every module's pom, even the ones -pl leaves out
COPY pom.xml .
COPY modules/cloudsim/pom.xml modules/cloudsim/
COPY modules/cloudsim-examples/pom.xml modules/cloudsim-examples/
COPY modules/cloudsim-gym/pom.xml modules/cloudsim-gym/
COPY modules/cloudsim/src modules/cloudsim/src
COPY modules/cloudsim-gym/src modules/cloudsim-gym/src
# ~/.m2 stays in a BuildKit cache, so a source change does not download the dependencies again
RUN --mount=type=cache,target=/root/.m2 \
    mvn -B -q --no-transfer-progress -DskipTests -pl modules/cloudsim-gym -am package

# ---- Stage 2: Python packages ----
FROM python:3.12.8-slim-bookworm AS py-build
ARG TRAIN=1
COPY marl/requirements.txt marl/requirements-train.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$TRAIN" = "1" ]; then req=/tmp/requirements-train.txt; else req=/tmp/requirements.txt; fi \
    && pip install --prefix=/install --extra-index-url https://download.pytorch.org/whl/cpu -r "$req"

# ---- Stage 3: runtime ----
FROM python:3.12.8-slim-bookworm AS runtime
COPY --from=eclipse-temurin:21-jre-jammy /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk \
    PATH=/opt/java/openjdk/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONWARNINGS=ignore \
    PYTHONPATH=/app/marl
COPY --from=py-build /install /usr/local

# Same layout as the repository, so env.py finds the jar at its default path
WORKDIR /app
COPY --from=java-build /build/modules/cloudsim-gym/target/cloudsim-gym-7.0.1-jar-with-dependencies.jar \
     modules/cloudsim-gym/target/
COPY marl marl
COPY docs docs

RUN groupadd --gid 1000 marl && useradd --uid 1000 --gid marl --create-home marl \
    && mkdir -p marl/data marl/runs && chown -R marl:marl /app
USER marl
WORKDIR /app/marl
CMD ["python", "-m", "validation.tier0"]
