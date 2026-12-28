# PostgreSQL + plv8 built from source + pgvector. Pick the major version with
# --build-arg PG=18. PostgreSQL 19 needs plv8 3.2.5 or later.
ARG PG=17
ARG PGVECTOR_VERSION=1.0.0
# The image that pgvector is added to: the stage below, or an image that already
# has plv8, and then nothing is compiled. build-image.yml does that for 16.
ARG BASE=plv8

FROM postgres:${PG}-bookworm AS plv8

ARG PLV8_VERSION=v3.2.5

# plv8 3.2.5 on PostgreSQL 19: after any plv8 call, a statement timeout crashes the
# whole server on Arm, and a manual cancel sometimes does. The patch fixes that:
# https://github.com/plv8/plv8/issues/622. 17 and 18 get plv8 as released.
COPY plv8-pg19-signals.patch /tmp/

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential git ca-certificates pkg-config cmake ninja-build \
      postgresql-server-dev-${PG_MAJOR} libtinfo6 python3 \
    && git clone --depth 1 --branch ${PLV8_VERSION} https://github.com/plv8/plv8.git /tmp/plv8 \
    && cd /tmp/plv8 \
    && if [ "$PG_MAJOR" -ge 19 ]; then git apply --verbose /tmp/plv8-pg19-signals.patch; fi \
    && make && make install \
    && rm -rf /tmp/plv8 /tmp/plv8-pg19-signals.patch \
    && apt-get purge -y build-essential git cmake ninja-build && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

FROM pgvector/pgvector:${PGVECTOR_VERSION}-pg${PG}-bookworm AS pgvector

FROM ${BASE}

ARG LIB=/usr/lib/postgresql/${PG_MAJOR}/lib
ARG EXTENSION=/usr/share/postgresql/${PG_MAJOR}/extension
COPY --from=pgvector ${LIB}/vector.so ${LIB}/
COPY --from=pgvector ${LIB}/bitcode/vector.index.bc ${LIB}/bitcode/
COPY --from=pgvector ${LIB}/bitcode/vector ${LIB}/bitcode/vector
COPY --from=pgvector ${EXTENSION}/vector* ${EXTENSION}/
COPY --from=pgvector /usr/share/doc/pgvector /usr/share/doc/pgvector
