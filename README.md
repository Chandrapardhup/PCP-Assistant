# PCP Assistant — Three-Tier Architecture

A production-ready, three-tier AI chat and image generation application built with **Nginx + HTML/CSS/JS** (Frontend), **Python/Flask + Gunicorn** (Backend), and **MongoDB** (Database), containerized with **Docker Compose** and configured for **AWS ECS Fargate** + **GitHub Actions CI/CD**.

## Architecture

```mermaid
flowchart LR
    User["User Browser"] -->|HTTPS| ALB["AWS Application Load Balancer"]
    ALB --> Frontend["Frontend Tier (Nginx, non-root)"]
    Frontend -->|/api, /auth, /health| Backend["Backend Tier (Flask + Gunicorn, non-root)"]
    Backend -->|PyMongo| MongoDB["Database Tier (MongoDB 7 / Atlas / DocumentDB)"]
    Backend -->|HTTPS| OpenRouter["OpenRouter AI API"]
    Backend -->|HTTPS| HuggingFace["HuggingFace Inference API"]
```

## Project Structure

- `frontend/` — Static HTML/CSS/JS, runtime `env.js` config, `nginx.conf`, non-root `Dockerfile`
- `backend/` — Modular Flask application (`app/config.py`, `app/db.py`, `app/routes/`, `app/services/`, `app/utils/security.py`), `pytest` suite, non-root `Dockerfile`
- `docker-compose.yml` — Local three-tier stack with private `pcp_internal` network, persistent `mongo_data` volume, health checks, and restart policies
- `aws/ecs-task-definition.json` — ECS Fargate task definition with AWS Secrets Manager and CloudWatch Logs
- `.github/workflows/ci-cd.yml` — Automated testing, frontend validation, Docker build, Trivy vulnerability scan, ECR push, and ECS deployment

## Docker Setup

1. Copy `.env.example` to `.env` and fill in your secrets (`SECRET_KEY`, `JWT_SECRET`, `MONGO_ROOT_PASSWORD`, `OPENROUTER_API_KEY`, etc.):
   ```bash
   cp .env.example .env
   ```
2. Start all three tiers:
   ```bash
   docker compose up -d --build
   ```
3. Access the application at `http://localhost:3000` and health check at `http://localhost:3000/health`.

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `SECRET_KEY` | Flask session secret | Random hex |
| `JWT_SECRET` | JWT signing secret (`HS256`) | `SECRET_KEY` |
| `MONGO_URI` | MongoDB connection string | `mongodb://localhost:27017` |
| `MONGO_DB_NAME` | MongoDB database name | `pcp_assistant` |
| `CORS_ORIGINS` | Comma-separated approved origins | `http://localhost:3000,http://localhost:80` |
| `API_BASE_URL` | Frontend API base URL (empty for Nginx proxy) | `""` |
| `OPENROUTER_API_KEY` | OpenRouter API key for AI chat | `""` |
| `HUGGINGFACE_TOKEN` | HuggingFace token for image generation | `""` |
| `GOOGLE_CLIENT_ID` | Google OAuth client ID (optional) | `""` |

## API Endpoints

- `GET /health` — Health check (verifies MongoDB ping)
- `POST /register` — Register user (returns JWT)
- `POST /login` — Authenticate user (returns JWT)
- `POST /logout` — Clear session
- `POST /auth/google` — Google OAuth login
- `GET /api/user` / `DELETE /api/account` — User profile & account deletion
- `GET /api/chats`, `POST /api/chat/new`, `GET/DELETE /api/chat/<id>`, `POST /api/chat/<id>/message`, `POST /api/chat/<id>/regenerate`, `PUT /api/chat/<id>/rename`, `DELETE /api/chat/<id>/clear`, `GET /api/chat/<id>/export`, `POST /api/import-chats`, `GET /api/export-all`
- `GET/PUT /api/settings` — User preferences
- `POST /api/image/generate`, `GET /api/image/models` — Image generation

## Testing

```bash
cd backend
pip install -r requirements.txt
python -m pytest -v
```

## AWS Deployment & CI/CD

1. Create ECR repositories (`pcp-assistant-backend`, `pcp-assistant-frontend`), an ECS Fargate cluster/service behind an HTTPS Application Load Balancer, and a MongoDB Atlas or Amazon DocumentDB cluster.
2. Store secrets in AWS Secrets Manager (`pcp-assistant/prod`) and update `aws/ecs-task-definition.json`.
3. Configure `AWS_DEPLOY_ROLE_ARN` in GitHub Secrets and `AWS_REGION` in GitHub Variables.
4. Push to `main` to trigger `.github/workflows/ci-cd.yml` (tests -> build -> Trivy scan -> ECR push -> ECS deploy).
