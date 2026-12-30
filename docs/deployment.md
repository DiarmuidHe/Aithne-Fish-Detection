# Deployment

This is the one-server deployment, with files, database and GPU on the same machine. To use S3, RDS
and a GPU Lambda function instead, follow [deployment-aws.md](deployment-aws.md).

`docker-compose.prod.yml` puts the app behind HTTPS and closes everything else. You need a server
with Docker Compose 2.24 or newer, a domain whose DNS points at it, and ports 80 and 443 open.

## First start

1. Create `.env` beside the Compose files. `openssl rand -hex 32` makes a suitable secret; use a
   different one for each.

   ```text
   SITE_DOMAIN=fish.example.org
   JWT_SECRET=...
   POSTGRES_PASSWORD=...
   ```

   Then `chmod 600 .env`. Bring over only the other values you use, such as the Fishial keys.

2. Let the API's unprivileged user write the data directory:

   ```bash
   sudo chown -R 10001:10001 data
   ```

3. Start it. Leave out the GPU file for mock mode.

   ```bash
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.prod.yml up -d --build
   ```

   Setting `COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml:docker-compose.prod.yml` in
   `.env` lets you type plain `docker compose` from then on, and avoids starting the development
   stack on a server by mistake.

4. Create the first account:

   ```bash
   docker compose exec api python -m app.manage create-user ann
   ```

In production the API refuses to start with a missing or weak `JWT_SECRET`, a default database
password, an open host list, or the CVAT development tools on. `docker compose logs api` says which.

## Moving existing data to the server

The videos are in `data/` and everything about them is in PostgreSQL, so move both. On the old
machine:

```bash
docker compose exec -T postgres pg_dump -U fish -Fc fish_monitor > fish.dump
```

Copy `data/uploads`, `data/outputs`, `data/jobs`, `data/models` and `fish.dump` across, then on the
server restore before the API starts for the first time:

```bash
docker compose up -d --wait postgres
docker compose exec -T postgres pg_restore -U fish -d fish_monitor --no-owner < fish.dump
docker compose up -d --build
```

`POSTGRES_PASSWORD` is only read when the database volume is first created. To change it later:

```bash
docker compose exec postgres psql -U fish -d fish_monitor -c "\password fish"
```

then put the same value in `.env` and run `docker compose up -d`.

## How sign-in works

- Passwords are hashed with Argon2id (64 MiB, 3 passes).
- Signing in sets a signed JWT in a cookie that scripts cannot read and that browsers send only to
  this site over HTTPS. The token also names a row in `auth_sessions`, checked on every request, so
  signing out, changing a password or disabling an account takes effect at once.
- Sessions end after 12 hours, or 2 hours without use (`SESSION_MAX_HOURS`, `SESSION_IDLE_MINUTES`).
- Five wrong passwords from one address lock that address out of that account for 15 minutes. There
  are wider limits per address and per account.
- Requests that change something must come from the site's own pages, and are refused without a valid
  token before their body is read.
- Ownership is applied to every query in `app/db/scoping.py`. Someone else's video answers 404, the
  same as one that does not exist.

Changing `JWT_SECRET` signs everybody out. Do that if you think it has leaked.

## Keeping it safe

- Back up daily, and copy the result off the server: the `pg_dump` above plus `data/uploads`.
- Rebuild monthly for security fixes: `docker compose build --pull && docker compose up -d`.
- There is no storage limit per account. Any account can upload files of up to `MAX_UPLOAD_BYTES`
  (5 GB) and spend Fishial calls, so give accounts to people you trust and watch free disk space.
- The live worker watches one camera at a time for the whole server, not one per account.
- There is no password reset by email. Run `set-password` for anyone who is locked out.
