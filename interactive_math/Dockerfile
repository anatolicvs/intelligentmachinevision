# syntax=docker/dockerfile:1

# Image of the interactive_math web site (ours). The site is static: each notebook is one HTML page,
# and Python runs in the browser of the visitor (Pyodide). The build context is interactive_math/:
#   gcloud run deploy --source interactive_math        (deploy/deploy.sh)
#   docker build -t interactive-math interactive_math  (deploy/cloudbuild.yaml does the same)
#   docker run --rm -p 8080:8080 interactive-math      (then open http://localhost:8080)
# deploy/DEPLOY.md explains the build and the deployment.
#
# Each base image has its version and its digest: the digest names one exact image, a tag can move.
# `./book versions` shows a newer version and a known weakness of a pinned one.

FROM docker.io/library/python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MARIMO_SKIP_UPDATE_CHECK=1

WORKDIR /src/interactive_math
COPY deploy/requirements-build.txt deploy/requirements-build.txt
RUN pip install --no-deps --require-hashes -r deploy/requirements-build.txt

# .dockerignore keeps the caches, the old _site/ export, recall/, the documents and the tests out.
COPY . .

# The git commit of the build (deploy/cloudbuild.yaml sets it, or ./book deploy writes deploy/commit); it goes into version.json.
# build_site.py downloads the programs of the chapter pages and compares each with its SHA-256 in deploy/runtime.lock.json.
ARG BUILD_SHA=unknown
RUN python deploy/build_site.py --out /site --build-sha "${BUILD_SHA}"
# The address ranges of the countries of deploy/config.env, for nginx (the list is pinned in deploy/countries.lock.json).
RUN python deploy/countries.py /countries
# COPY keeps the file modes of the build context, and nginx runs as uid 101: make the files readable for all.
RUN chmod 0644 deploy/nginx.conf && chmod -R a+rX /site /countries

# The official nginx image, stable line. It holds a web server and no Python, no compiler and no package of the build.
FROM docker.io/library/nginx:1.30.9-alpine-slim@sha256:2192246648c6f5e77d39051cc572201eca0eb006a4bad0347eeab4768415b682

COPY --from=build /src/interactive_math/deploy/nginx.conf /etc/nginx/nginx.conf
COPY --from=build /countries/ /etc/nginx/
COPY --from=build /site /usr/share/nginx/site

# nginx reads its configuration here once: a wrong line stops the build, not the start of the site.
# This also writes the compact copy of the IPv4 country list, which uid 101 could not write later.
RUN nginx -t && rm -rf /tmp/*

# nginx runs as the user nginx (uid 101), never as root: nginx.conf listens on port 8080 and writes below /tmp only.
# The image starts nginx directly, without the start scripts of the base image.
USER 101
EXPOSE 8080
ENTRYPOINT ["nginx", "-g", "daemon off;"]
