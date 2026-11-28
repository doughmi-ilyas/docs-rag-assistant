# Docker basics

A Docker image is a read-only template built from a Dockerfile. A container is a running instance of an image.

## Dockerfile tips

Put the instructions that change rarely, such as installing dependencies, before copying the source code so the build cache is reused. Use a slim base image to keep the image small. Run the application as a non-root user.

## Docker Compose

Docker Compose describes several containers in one file, for example an API and its database. Run docker compose up to start them together. Volumes keep data after a container is removed.
