# syntax=docker/dockerfile:1

# Image of the interactive_math web site (ours). The site is static: each notebook is one HTML page,
# and Python runs in the browser of the visitor (Pyodide). The build context is interactive_math/:
#   gcloud run deploy --source interactive_math        (deploy/deploy.sh)
#   docker build -t interactive-math interactive_math  (deploy/cloudbuild.yaml does the same)
#   docker run --rm -p 8080:8080 interactive-math      (then open http://localhost:8080)
# deploy/DEPLOY.md explains the build and the deployment.

# ---------------------------------------------------------------------------------------------
# Stage 1: export every notebook of curriculum.json to one HTML page, then write the index page.
# The build fails when one export fails. marimo and uv come from a hashed lock file.
# ---------------------------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------------------------
# Stage 2: serve the pages. The base image runs nginx as uid 101 (not root) on port 8080.
# The pages belong to root, so the nginx process can read them but not change them.
# A new folder (not /usr/share/nginx/html) keeps the welcome and 50x pages of the base image out.
# ---------------------------------------------------------------------------------------------
FROM docker.io/nginxinc/nginx-unprivileged:1.30.6-alpine3.24-slim

COPY deploy/nginx.conf /etc/nginx/nginx.conf
COPY --from=build /site /usr/share/nginx/site

USER 101
EXPOSE 8080
