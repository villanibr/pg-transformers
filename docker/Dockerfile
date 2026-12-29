# PostgreSQL + plv8 built from source + pgvector. Pick the major version with
# --build-arg PG=18. PostgreSQL 19 needs plv8 3.2.5 or later. The last stage is
# the official image plus the files of the two extensions: no build tools.
ARG PG=17
ARG PGVECTOR_VERSION=1.0.0
# Where the plv8 files come from: the stage below, or an image that already has
# them, and then nothing is compiled. build-image.yml does that for 16.
ARG BASE=plv8

FROM postgres:${PG}-bookworm AS postgres

FROM postgres AS plv8

ARG PLV8_VERSION=v3.2.5

# plv8 3.2.5 on PostgreSQL 19: after any plv8 call, a statement timeout crashes the
# whole server on Arm, and a manual cancel sometimes does. The patch fixes that:
# https://github.com/plv8/plv8/issues/622. 17 and 18 get plv8 as released.
COPY plv8-pg19-signals.patch /tmp/

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential git ca-certificates pkg-config cmake ninja-build \
      postgresql-server-dev-${PG_MAJOR}=${PG_VERSION} libtinfo6 python3 \
    && git clone --depth 1 --branch ${PLV8_VERSION} https://github.com/plv8/plv8.git /tmp/plv8 \
    && cd /tmp/plv8 \
    && if [ "$PG_MAJOR" -ge 19 ]; then git apply --verbose /tmp/plv8-pg19-signals.patch; fi \
    && make && make install \
    && rm -rf /tmp/plv8

FROM pgvector/pgvector:${PGVECTOR_VERSION}-pg${PG}-bookworm AS pgvector

# plcoffee and plls come with plv8 3.1. The ls fails when BASE has no plv8 for PG.
FROM ${BASE} AS built
ARG PG
RUN mkdir /out && cd / && find usr/lib/postgresql/${PG} usr/share/postgresql/${PG} \
      \( -name 'plv8*' -o -name 'plcoffee*' -o -name 'plls*' \) -prune \
      -exec cp -a --parents -t /out {} + \
    && ls /out/usr/lib/postgresql/${PG}/lib/plv8*.so \
          /out/usr/share/postgresql/${PG}/extension/plv8.control

FROM postgres

# so that the server can check certificates (sslrootcert=system)
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=built /out/ /
ARG LIB=/usr/lib/postgresql/${PG_MAJOR}/lib
ARG EXTENSION=/usr/share/postgresql/${PG_MAJOR}/extension
COPY --from=pgvector ${LIB}/vector.so ${LIB}/
COPY --from=pgvector ${LIB}/bitcode/vector.index.bc ${LIB}/bitcode/
COPY --from=pgvector ${LIB}/bitcode/vector ${LIB}/bitcode/vector
COPY --from=pgvector ${EXTENSION}/vector* ${EXTENSION}/
COPY --from=pgvector /usr/share/doc/pgvector /usr/share/doc/pgvector
