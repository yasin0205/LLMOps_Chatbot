# EC2 manual deploy
---

## What this document is

The step-by-step way to put your app on one AWS EC2 server by hand, without CI/CD. Every command below is exactly the one from your file. The paragraphs in
this style ("What it does", "Notes") are the added explanations.

It is also a good way to understand what the automatic CodeDeploy rollout (`cd.yaml`) does for you. The scripts in `deploy/codedeploy/scripts/` (I have not seen
them) most likely run steps 4 to 6 of this document.

### The flow

```text
once, on a new server                                   every deploy
------------------------                                -----------------------------------------------
1. install Docker                                       4. write .env from Secrets Manager   (the keys)
2. install the AWS CLI                                  5. get docker-compose.yml from S3     (what to run)
3. make /opt/campusx-rag, check the IAM role            6. log in to ECR, pull the images, start the containers
                                                           |
                                                           v
                                                        Verify: /health, /health/dependencies, the page on port 8501
```

```text
what the server talks to:

   EC2 server --(IAM role)--> Secrets Manager  "api-keys"          -> .env  (OpenAI key, Langfuse keys, admin key)
              --(IAM role)--> S3  llmops-rag-compose                -> docker-compose.yml
              --(IAM role)--> ECR 742912970220.dkr.ecr.eu-north-1   -> the two images (campusx-rag-api, campusx-rag-frontend), built by cd.yaml
```

### What must already exist (before step 1)

- an Ubuntu EC2 instance, with a public IP address if you want to open it from your laptop
- an IAM role attached to the instance (an "instance profile") that allows: `secretsmanager:GetSecretValue`, pulling from ECR, and `s3:GetObject` (see `README.md` step 1)
- a security group that lets you in: SSH (port 22) from your address, and the page (port 8501). **Think before opening port 8000**, see the security notes at the end
- the Secrets Manager secret `api-keys` (a JSON object with the five keys listed in step 4)
- the S3 bucket `llmops-rag-compose` with your `docker-compose.yml` inside
- the two images in ECR (`cd.yaml` pushes them after CI succeeds)

---

## 1. Install Docker Engine

**What it does:** installs Docker from Docker's own package repository, so you get a current version (the one in Ubuntu's default repository is older).
Three parts: add Docker's signing key, add the repository, install the packages.

Add Docker's official GPG key:

```bash
sudo apt-get update
sudo apt-get install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
```

**What it does:** `apt-get update` refreshes the package list. `install -d` makes the folder `/etc/apt/keyrings` (mode 0755). `curl -fsSL` downloads the key
(`-f` fail on errors, `-s` quiet, `-S` but show errors, `-L` follow redirects), and `-o` saves it. `chmod a+r` lets everyone read it. The key lets apt check that
the Docker packages really come from Docker.

Add the repository to Apt sources:

```bash
sudo tee /etc/apt/sources.list.d/docker.sources > /dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
sudo apt-get update
```

**What it does:** writes a small file that tells apt where Docker's packages are. `tee` writes to the file with sudo rights (a plain `>` would not), and
`> /dev/null` hides tee's echo. The `<<EOF ... EOF` block is the file's content. Because `EOF` is not in quotes, the shell fills in the two `$(...)` parts BEFORE
writing: `Suites` becomes your Ubuntu release name (for example `noble`) and `Architectures` becomes `amd64` or `arm64`.

Install the latest version:

```bash
sudo apt-get install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

**What it does:** installs the Docker engine (`docker-ce`), its command (`docker-ce-cli`), the container runtime (`containerd.io`), the builder (`docker-buildx-plugin`)
and Compose (`docker-compose-plugin`, which gives you the command `docker compose`, with a space).

Verify:

```bash
sudo docker run hello-world
```

**What it does:** downloads a tiny test image and runs it. If it prints "Hello from Docker!", the install works.

**Notes**
- Every command needs `sudo`, because your user is not in the `docker` group. You can add yourself (`sudo usermod -aG docker $USER`, then log in again), but members of
  that group have the power of root on the machine, so many people keep `sudo`.
- `apt-get install` asks for a "yes" when run by hand. In a script, add `-y`.
- Docker starts by itself after the install and again after every reboot.

---

## 2. Install AWS CLI v2

**What it does:** installs the `aws` command, which the next steps use to read secrets, files and images from AWS. (Ubuntu images do not include it.)

```bash
sudo apt-get install unzip
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
sudo ./aws/install
```

**What it does:** installs `unzip`, downloads the installer from AWS, unpacks it into a folder called `aws`, and runs the installer.

Verify:

```bash
aws --version
```

Clean up:

```bash
rm -rf awscliv2.zip aws
```

**What it does:** deletes the downloaded zip and the unpacked installer (the CLI itself stays installed).

> On arm64 (Graviton) instances swap the URL for
> `awscli-exe-linux-aarch64.zip`.

**Notes**
- To update the CLI later, run the installer again with `sudo ./aws/install --update`.
- This is the Linux x86-64 installer. Check your server's type with `uname -m` (`x86_64` = this URL, `aarch64` = the arm64 URL).
- The same image architecture matters for Docker: `cd.yaml` builds `linux/amd64` images by default, so an arm64 (Graviton) server would need arm64 images
  (add `platforms: linux/arm64` to the build steps).

---

## 3. Create the app directory

**What it does:** makes the folder where the app's files will live: `.env` and `docker-compose.yml`. `/opt` is the usual place for add-on software.

```bash
sudo mkdir -p /opt/campusx-rag
sudo chown "$USER":"$USER" /opt/campusx-rag
cd /opt/campusx-rag
```

**What it does:** `mkdir -p` creates the folder (no error if it exists), `chown` gives it to your user (so you do not need `sudo` to write there), `cd` goes into it.

The instance's IAM role must already allow `secretsmanager:GetSecretValue`,
ECR pull, and `s3:GetObject` — see [README.md](README.md) step 1. Confirm the
role is attached:

```bash
aws sts get-caller-identity
```

**What it does:** asks AWS "who am I?". It prints the account number and the ARN of the identity. On a server with a role attached, the ARN contains
`assumed-role/<role name>/...`. If you get an error like "Unable to locate credentials", no role is attached to the instance. (No keys are stored on the
server: the role gives temporary credentials automatically. That is the safe way.)

---

## 4. Write `.env` from Secrets Manager (`api-keys`)

**What it does:** builds the `.env` file that the containers read (`env_file: .env` in the compose file). The values come from one secret in AWS Secrets
Manager, so the keys are never typed on the server or stored in git.

```bash
sudo apt-get install jq
aws secretsmanager get-secret-value \
  --secret-id api-keys \
  --region eu-north-1 \
  --query SecretString --output text \
  | jq -r 'to_entries[] | "\(.key)=\(.value)"' > /opt/campusx-rag/.env
chmod 600 /opt/campusx-rag/.env
```

**What it does, piece by piece:**
- `get-secret-value --secret-id api-keys` reads the secret. `--query SecretString --output text` prints only its text, which is a JSON object like
  `{"OPENAI_API_KEY": "...", "ADMIN_API_KEY": "..."}`.
- `jq -r 'to_entries[] | "\(.key)=\(.value)"'` turns each pair into a line `KEY=value`. (`to_entries` makes a list of key/value pairs, `[]` goes through them, `-r`
  prints raw text without quotes.)
- `> /opt/campusx-rag/.env` writes the lines into the file, and `chmod 600` makes the file readable only by its owner.

Sanity check (keys only, not values):

```bash
cut -d= -f1 /opt/campusx-rag/.env
```

**What it does:** prints the part before the `=` of every line, so you see the names without the secret values.

Expect: `OPENAI_API_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY`,
`LANGFUSE_BASE_URL`, `ADMIN_API_KEY`.

**Notes**
- The file exists with the default permissions for a moment, before `chmod 600` runs. To close that gap, set a strict mask first:
  `(umask 077; aws secretsmanager ... > /opt/campusx-rag/.env)`. The same applies to the redeploy command at the end.
- A value that contains `$`, a quote, `#` or a line break can be misread by Compose when it reads the file. API keys normally do not, but if a container
  fails with an odd key error, look at that line (the check above shows only names; use `grep` for the one key if you must).
- Today both containers receive this whole file (`env_file: .env`). The frontend only needs `OPENAI_API_KEY`. See the notes in `docker-compose.yml`.

---

## 5. Pull the compose file from S3

**What it does:** gets the file that says which containers to run, from your S3 bucket.

```bash
aws s3 cp s3://llmops-rag-compose/docker-compose.yml /opt/campusx-rag/docker-compose.yml --region eu-north-1
```

**Notes**
- This is NOT the `docker-compose.yml` in the root of your project. The server must start the finished images from ECR, so its compose file has `image:` lines
  with the ECR address (and no `build:`). I have not seen that file. I have only seen the local `docker-compose.yml` of the project root.
- This path uses the bucket `llmops-rag-compose`. The automatic rollout in `cd.yaml` uses a different bucket (``) and a compose file from
  `deploy/codedeploy/`. So there are two ways to deploy with two sources for the compose file. Nothing in `cd.yaml` updates this bucket, so keep the file here
  in step with the one in `deploy/codedeploy/`, or use only one of the two ways.

---

## 6. Log in to ECR, pull, and start

**What it does:** lets Docker download your private images from ECR, downloads them, and starts the containers.

```bash
aws ecr get-login-password --region eu-north-1 \
  | sudo docker login --username AWS --password-stdin 742912970220.dkr.ecr.eu-north-1.amazonaws.com
```

**What it does:** asks AWS for a temporary password for ECR (valid for 12 hours) and gives it to `docker login` through a pipe (`--password-stdin` keeps the
password out of the command line and the shell history). The username is always `AWS`. `742912970220.dkr.ecr.eu-north-1.amazonaws.com` is your registry: your
AWS account number plus the region. After 12 hours, log in again before pulling.

```bash
cd /opt/campusx-rag
sudo docker compose pull
sudo docker compose up -d
sudo docker compose ps
```

**What it does:**
- `docker compose pull` downloads the newest images for every service in the compose file.
- `docker compose up -d` creates and starts the containers (`-d` = in the background, "detached"). If an image changed since the last start, that container is replaced.
- `docker compose ps` lists the containers and their state (they should say "running" or "Up").

---

## Verify

**What it does:** checks from the server itself that everything answers.

```bash
curl http://localhost:8000/health
curl http://localhost:8000/health/dependencies   # live LLM + retriever probe, up to ~90s
sudo docker compose logs -f
```

**What it does:**
- `/health` answers at once: `{"message": "welcome to campusx chatbot"}`. It only shows the app is up.
- `/health/dependencies` really calls the LLM and the retriever, so it takes seconds, up to about 90 (the front end waits up to 90 seconds for it). It also costs a little.
  `"overall_health": "healthy"` is the goal. Remember the API answers HTTP 200 even when something is unhealthy, so read the JSON.
- `logs -f` follows the log of all containers (stop with Ctrl+C). Add a service name to see one: `sudo docker compose logs -f api`.

From your laptop: `http://<public-ip>:8501` (frontend), `http://<public-ip>:8000`
(API).

**Notes**
- If the page does not open from your laptop but works with `curl` on the server, the security group is blocking the port.
- If `/health/dependencies` says the retriever is unhealthy with "No documents returned", the vector store is empty (the image was built without transcripts) or the contextual
  compression removed every chunk for the probe question.

---

## Redeploy later (new `:latest` images or rotated secret)

**What it does:** updates a running server. It repeats the three "every deploy" steps (secret, compose file, images), then restarts what changed. Use it after
`cd.yaml` has pushed new images, or after you changed a key in Secrets Manager.

```bash
cd /opt/campusx-rag
aws secretsmanager get-secret-value --secret-id api-keys --region eu-north-1 \
  --query SecretString --output text \
  | jq -r 'to_entries[] | "\(.key)=\(.value)"' > .env && chmod 600 .env
aws s3 cp s3://llmops-rag-compose/docker-compose.yml ./docker-compose.yml --region eu-north-1
aws ecr get-login-password --region eu-north-1 \
  | sudo docker login --username AWS --password-stdin 742912970220.dkr.ecr.eu-north-1.amazonaws.com
sudo docker compose pull && sudo docker compose up -d
sudo docker image prune -f
```

**What it does:** lines 2 to 4: rewrite `.env` from the secret and lock it. Line 5: get the compose file again. Lines 6 to 7: log in to ECR again (the last login may have
expired). Line 8: pull and restart (`&&` runs the second command only if the first one worked). Last line: `docker image prune -f` deletes old, unused ("dangling") images
without asking (`-f`), so the disk does not fill up.

**Notes**
- A container reads `.env` only when it is created. Compose usually notices a changed `.env` and recreates the container, but if a container keeps an old key after
  you rotated a secret (and the images did not change), force it: `sudo docker compose up -d --force-recreate`.
- The images are pulled by the tag `:latest`, which always moves to the newest build. That is simple, but you cannot go back to the previous version with it.
  To roll back, deploy an image by its commit tag (the `cd.yaml` workflow pushes both tags).
- The API is stopped and started again, so there is a short moment when it does not answer.

---

## Things to check before you rely on this server

1. **Do not leave port 8000 open to the whole internet.** Anyone could call `/chat` (about 9 LLM calls each, on your OpenAI bill) and `/health/dependencies`. The page
   reaches the API inside the Docker network (`http://api:8000`), so only port 8501 needs to be reachable from outside. Close 8000 in the security group, or
   publish it only to the server itself (`"127.0.0.1:8000:8000"` in the compose file).
2. **There is no HTTPS.** The page and the API use plain `http://`. The admin key (`X-Admin-Key`) and the chat travel unencrypted. Put a reverse proxy or a load balancer with a certificate
   in front (Caddy, nginx, or an AWS load balancer), or at least do not use the admin endpoints over the internet.
3. **The page has no login.** Anyone who reaches port 8501 can use it, and everyone shares the same `sessions.json` (see the notes in `app.py`).
4. **Two ways to deploy.** This manual way (bucket `llmops-rag-compose`) and CodeDeploy (bucket ``) can disagree. Pick one as the main way.
   The CodeDeploy way also needs the CodeDeploy agent installed on the server, which this document does not cover (see `codedeploy_steps.md`).
5. **Region and account are typed in the commands** (`eu-north-1`, the registry address). They match `AWS_REGION` in `cd.yaml`. If you ever change region or account, change them in every command.
