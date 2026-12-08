# syntax=docker/dockerfile:1

# Image of the interactive_math web site (ours). The site is static: each notebook is one HTML page,
# and Python runs in the browser of the visitor (Pyodide). The build context is interactive_math/:
#   gcloud run deploy --source interactive_math        (deploy/deploy.sh)
#   docker build -t interactive-math interactive_math  (deploy/cloudbuild.yaml does the same)
#   docker run --rm -p 8080:8080 interactive-math      (then open http://localhost:8080)
# deploy/DEPLOY.md explains the build and the deployment.

FROM docker.io/library/python:3.12.16-slim-trixie AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MARIMO_SKIP_UPDATE_CHECK=1

WORKDIR /src/interactive_math
COPY deploy/requirements-build.txt deploy/requirements-build.txt
RUN pip install --no-deps --require-hashes -r deploy/requirements-build.txt

# .dockerignore keeps the caches, the old _site/ export, recall/, the documents and the tests out.
COPY . .

# The git commit of the build (deploy/cloudbuild.yaml sets it); it goes into version.json.
ARG BUILD_SHA=unknown
RUN python deploy/build_site.py --out /site --build-sha "${BUILD_SHA}"
# COPY keeps the file modes of the build context, and nginx runs as uid 101: make the files readable for all.
RUN chmod 0644 deploy/nginx.conf && chmod -R a+rX /site

FROM docker.io/nginxinc/nginx-unprivileged:1.30.6-alpine3.24-slim

COPY --from=build /src/interactive_math/deploy/nginx.conf /etc/nginx/nginx.conf
COPY --from=build /site /usr/share/nginx/site

USER 101
EXPOSE 8080
