# Docker Deployment Guide

Replace placeholders with your own image name and Docker Hub account before running commands.

## 1. Build the image

\`\`\`bash
docker build -t papeer .
\`\`\`

The build installs the core application requirements plus the optional local Unstructured ingestion stack. System packages for libmagic, Poppler, Tesseract, and image inference are installed in the image. No Unstructured hosted API is used.

## 2. Log in to Docker Hub and publish the image

\`\`\`bash
docker login
docker tag papeer <dockerhub-username>/papeer:latest
docker push <dockerhub-username>/papeer:latest
\`\`\`

## 3. Prepare runtime environment variables on the host

Create a private environment file on the deployment host. Do not bake API keys into the Docker image or commit this file to Git.

Example \`.env\`:

\`\`\`env
GOOGLE_API_KEY=your_google_gemini_api_key
GOOGLE_GENAI_USE_VERTEXAI=false
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIM=3072
GEMINI_MAX_RETRIES=1
GEMINI_TIMEOUT=60
TAVILY_API_KEY=your_tavily_api_key
QDRANT_URL=https://your-qdrant-cluster-url
QDRANT_API_KEY=your_qdrant_api_key
\`\`\`

Restrict file permissions where supported (for example, \`chmod 600 .env\` on Linux).

## 4. Pull and run the container on EC2

\`\`\`bash
docker pull <dockerhub-username>/papeer:latest

docker volume create papeer-assets
docker volume create papeer-model-cache

docker run -d \\
  --name papeer \\
  --env-file .env \\
  -p 8501:8501 \\
  -v papeer-assets:/app/document_assets \\
  -v papeer-model-cache:/app/model_cache \\
  <dockerhub-username>/papeer:latest
\`\`\`

The named volumes retain extracted image/table assets and downloaded local layout-model weights when the container is replaced. Qdrant Cloud continues to store vectors and text/metadata payloads.

## 5. Access the app

Open:

\`\`\`
http://<your-ec2-public-ip>:8501
\`\`\`

Ensure TCP port 8501 is permitted by the EC2 security group. For public production access, place the application behind HTTPS and an appropriate reverse proxy or load balancer.

## Useful commands

\`\`\`bash
docker ps
docker logs papeer
docker stop papeer
docker start papeer
docker rm papeer
\`\`\`

## Persistence and operational notes

- Qdrant Cloud stores document chunks, vectors, and asset-path metadata.
- The \`papeer-assets\` volume stores extracted PDF figure/table image files. Do not remove it while Qdrant payloads still refer to those files.
- The \`papeer-model-cache\` volume retains local model weights, avoiding repeat downloads after container replacement.
- The application's SQLite checkpoint database and session metadata remain in the container filesystem in this baseline. Configure and test durable storage for those files before relying on session history across container replacement or redeployment.
- First-time PDF \`hi_res\` parsing may take longer while local model weights are downloaded. Later runs can reuse the model cache.
- This branch does not add image-pixel embeddings or a vision-language model. Existing Gemini embeddings remain text-only.
- User authentication and per-user authorization are also required before exposing the current shared session UI to multiple public users.
