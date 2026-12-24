# SLT-VIBE

SLT-VIBE is a locally run assistant with browser and terminal interfaces and local speech and language models. It can generate text with Gemma, answer using imported question/answer pairs, answer questions about indexed PDFs, and optionally capture and synthesize speech.

## Architecture

```mermaid
flowchart LR
    user([User]) -->|typed input| ui[Web UI or terminal CLI]
    ui --> app[Assistant]
    user -->|spoken input| stt[Speech to text]
    stt --> app

    app -->|PDF context search| db[(ChromaDB)]
    db -->|retrieved context| app
    app -->|Q&A pair search| pairs[Q&A pair lookup]
    pairs <--> db
    pairs -->|matched answer| app

    app -->|prompt and context| model[Local Gemma]
    model -->|text response| ui
    ui -->|text response| user
    app -->|spoken response| tts[Text to speech]
    tts --> user

    docs[PDFs and Q&A data] -->|import| db
    models[(Local model files)] -.-> model
    models -.-> stt
    models -.-> tts
```

## Features

- Record audio and transcribe speech locally with a Finnish Wav2Vec2 model.
- Generate responses with a local Gemma GGUF model.
- Speak generated responses with Piper TTS.
- Use individual speech-to-text, text-generation, text-to-speech, and audio-device options from the terminal menu.
- Index PDF content into a persistent Chroma vector database for retrieval-augmented responses.
- Store and retrieve sample question-and-answer data through Chroma.

The repository also contains legacy news and weather intent recognition, weather, YLE news, a standalone question-answering model, and conversation summarization modules. These are not currently initialized by the application at startup, so their corresponding integrations are not available in the default run.

## Project structure

```text
.
├── .github/workflows/       CI workflow for formatting and tests
├── doc/                     Benchmark results
├── documents/               Sample PDFs and question/answer JSON data
├── src/backend/
│   ├── app.py               Application startup and service orchestration
│   ├── web.py               Browser API
│   ├── web/                 Browser interface
│   ├── Dockerfile           Backend image definition
│   ├── .env.default         Default runtime configuration
│   ├── requirements.txt     Backend Python dependencies
│   └── local/
│       ├── audio.py         Microphone and audio-device handling
│       ├── stt.py           Speech-to-text
│       ├── text_gen.py      Local Gemma text generation
│       ├── tts.py           Piper text-to-speech
│       ├── chroma.py        PDF indexing and vector retrieval
│       ├── question.py      Standalone question-answering model
│       ├── context_manager.py Conversation summarization
│       ├── ir_service.py    Finnish intent recognition and routing
│       ├── intents/         Finnish intent definitions
│       ├── weather.py       Weather API integration
│       ├── yle.py           YLE Teletext/news integration
│       ├── baseform.py      Finnish word base-form handling
│       └── constants.py     Shared service and application constants
├── test/                    Python tests
├── devbox.json              Optional local development tools
├── devbox.lock              Locked Devbox package versions
├── docker-compose.yml       Container configuration and mounted data
├── docker-compose.web.yml   Web interface override
├── k8s/                     Kubernetes storage, model download and app manifests
├── download_models.py       Downloads the local models
└── run.sh                   Interactive setup, run, and test helper
```

## Requirements

- Python 3.11 for a local installation, or Docker with Docker Compose.
- Linux is the documented/tested target. Audio use requires working host audio devices; PipeWire is used by the Docker image.
- Several large model files are downloaded before the first run. Ensure sufficient disk space and network access.
- For a local Linux install, PortAudio and SoX are required by the audio stack. The Docker image installs these system packages itself.

## Run with Docker

Run these commands from the repository root, in order. **Step 2 is the model download command**: it downloads Gemma and the Finnish question-pair/PDF models into the host `models/` folder through the Docker volume mount. It does not download the optional speech models.

1. Prepare the data folders and build the image:
```bash
mkdir -p models documents chroma_data logs
docker compose build
```

2. Download the models needed for text chat and question answering:
```bash
docker compose run --rm --no-deps app python download_models.py --text-only --output-dir /models
```

3. Start the application:
```bash
docker compose run --rm app
```

Choose **3** to chat with Gemma. To use the question-pair retriever, choose **9**, enter `qa` (or `qa_test` for the test data), then choose **6** to ask questions. To answer questions about a PDF, choose **9** and enter its filename, then choose **7**. The first PDF question loads the Finnish QA model.

The repository includes an additional Finnish question-pair dataset based on Nordea Kiinnitysluottopankki Oyj's official 2024 annual report. It covers the mortgage bank (not the whole Nordea Group); the Group's 2024 annual report is published in English and Swedish. To import the Finnish dataset, choose **9**, enter `qa_nordea`, and then choose **6** to ask questions. The Nordea pairs are stored in their own Chroma collections, separate from the tractor datasets. Each pair cites its report page and the official report URL in its metadata.

To also use speech, download the speech models and enable host audio access (the downloader skips already downloaded model files):

```bash
docker compose run --rm --no-deps app python download_models.py --output-dir /models
docker compose -f docker-compose.yml -f docker-compose.audio.yml run --rm app
```

Audio mode requires Linux and usable `/dev/snd` devices. The text-only configuration does not request privileged access or expose unused ports. Both modes persist models, documents, Chroma data, and logs in the corresponding project directories.

Use trusted model files and restrict write access to the models directory.
The embedded Chroma client does not expose a Chroma REST server. ChromaDB has an
[unpatched advisory](https://github.com/advisories/GHSA-36p7-vc44-83pf)
affecting a server collection-update operation; do not expose a separate
Chroma server or allow untrusted collection updates while it remains unresolved.

## Web interface

After building the image and downloading the text models as above, start the web interface:

```bash
docker compose -f docker-compose.yml -f docker-compose.web.yml up
```

Open [http://localhost:8080](http://localhost:8080). Choose **Generative** for local Gemma, or **Question & answer** to look up the closest imported question pair. The configured `QA_DATASET` (`qa` by default, `qa_test`, or `qa_nordea`) is imported from `documents/` at startup. The web interface displays conversation history and includes recent messages in generative prompts; Q&A searches each question independently. Conversations are kept only in the current browser page. Previously indexed PDF content is used for generative context; importing PDFs still uses the CLI.

Web generation defaults to local Gemma. To opt in to cloud generation, configure
`VIBE_WEB_GENERATION_PROVIDER=gateway` together with `VIBE_GATEWAY_URL` and
`VIBE_GATEWAY_TOKEN` and run the authenticated gateway described below. The UI
discloses that generative prompts, recent history and retrieved PDF context are
sent to the gateway's provider. Q&A pair lookup remains local. Cloud errors do
not fall back to a local model. Only send data you are authorized to share.

**Vehicle intents** is a separate, local Finnish rule-based mode. First choose
the example manual: either the bundled Mitsubishi manual OGGL18E2 (2018) or an
old Fordson tractor manual. The mode uses selected example answers independently
of `QA_DATASET` and does not infer a user's vehicle model. It recognizes
only a small set of topics: car locking and EV, series and parallel hybrid
driving modes; tractor gears, engine power and firing order. For example, try
`Mikä on auton sähköajotila?` or `Kuinka monta vaihdetta traktorissa on?`.
Other questions, including truck questions, are rejected rather than sent to
the language model. Answers identify the selected example source, not the user's
vehicle: verify the correct manual and model before relying on them. The sample
answers are not a substitute for professional advice or a current vehicle
manual. If you later switch to cloud generation, recent conversation history,
including intent-mode messages, may be sent to the configured provider.

The optional cloud gateway also uses port 8080. To run it alongside the web interface, set `VIBE_WEB_PORT=8081` for the web Compose command and open `http://localhost:8081` instead.

For browser voice input and output, download the optional speech models first:

```bash
docker compose run --rm --no-deps app python download_models.py --output-dir /models
```

Select the microphone to record (up to 30 seconds), select it again to transcribe into the composer, and send the resulting text. Use **Listen** on an answer for speech playback. Audio is processed by Vibe's local Finnish models; the server does not need audio devices. The browser needs microphone permission, `MediaRecorder`, and a secure context: HTTPS or localhost. Voice is optional and the interface reports missing models.

For local development, install the same backend dependencies and models as in [Run locally](#run-locally), then run `python src/backend/app.py --web`. `WEB_HOST` and `WEB_PORT` control the listening address and port (defaults `0.0.0.0:8080`). Web mode does not initialize server audio devices.

**Access control:** the web service has no authentication or TLS. The Compose override binds only to localhost. Do not expose it directly to untrusted networks; use an authenticated HTTPS reverse proxy and appropriate network restrictions for shared deployments. HTTPS is also required for remote browser microphone access.

## Kubernetes

The manifests target a cluster with a default dynamic storage class. They run one replica with persistent model and Chroma volumes; Chroma's embedded database is not configured for concurrent replicas. The sample Q&A files are included in the image. Configure `QA_DATASET` in the deployment to select a dataset; supplying different pairs requires an image or volume containing the corresponding files at `/documents`.

1. Build and push the image to a registry accessible by the cluster. Replace the image in both `k8s/download-models.yaml` and `k8s/deployment.yaml` with that image and tag:

   ```bash
   docker build -f src/backend/Dockerfile -t YOUR_REGISTRY/vibe:YOUR_TAG .
   docker push YOUR_REGISTRY/vibe:YOUR_TAG
   ```

2. Provision the volumes and download models. The download job needs internet access and may take a long time. The default downloads text models only. For voice, remove `--text-only` from the job command **before** creating it, to download the Finnish speech models as well.

   ```bash
   kubectl apply -f k8s/storage.yaml
   kubectl apply -f k8s/download-models.yaml
   kubectl wait --for=condition=complete job/vibe-download-models --timeout=90m
   kubectl logs job/vibe-download-models
   ```

3. Start Vibe and connect locally:

   ```bash
   kubectl apply -f k8s/deployment.yaml
   kubectl rollout status deployment/vibe
   kubectl port-forward service/vibe 8080:80
   ```

   Open [http://localhost:8080](http://localhost:8080). To expose it remotely, provide an authenticated HTTPS ingress and network policy appropriate to your cluster. Model downloads and inference require substantial disk, memory, and CPU; the example requests 2 GiB for the app alone, so the node must have additional capacity for system services. Adjust PVC sizes and resource requests/limits for your models and storage class. The health endpoint checks that startup and Q&A import completed, not that every optional model can be loaded.

### OKE ARM with Foundry

The optional `k8s/oke/` manifests use one 50 GiB claim for models and Chroma,
one ARM worker labelled `vibe-workload=true`, and a Foundry gateway bound to the
pod's loopback interface. The worker may additionally carry the
`vibe-workload=true:NoSchedule` taint. Replace both image placeholders with
private ARM64 image tags and configure `vibe-registry` as an image pull secret.
Create the `vibe-foundry` secret with keys `endpoint`, `deployment`, `api-key`
and `gateway-token`; use a unique random gateway token. Do not commit credentials.

Apply the storage and download job first and wait for the job to complete, then
apply the deployment. The job uses `download_models.py --gateway` to download
embeddings and optional speech models without the unused local generation and
standalone QA models. Add `--text-only` to download embeddings only. The web
service remains `ClusterIP`; use port forwarding or an authenticated HTTPS
proxy rather than exposing it directly. OCI volumes, container registry storage,
and Foundry requests can incur charges.

For a temporary demo on an existing AMD64 node without new persistent volumes,
`kubectl kustomize k8s` renders an alternative deployment. It downloads models
in an init container and stores models and Chroma data in a 6 GiB `emptyDir`.
Both are lost when the pod is removed, and models must be downloaded again.
Replace the image placeholders as above and create the same registry and
Foundry secrets. Check node disk and memory headroom before using this demo.

The optional `k8s/oke/public-ingress.yaml` is specific to the workshop's
existing Traefik and public-IP certificate. It routes `/vibe/` to the
`vibe-demo` service and rate-limits chat and speech requests. It exposes the
app without authentication: anyone can use Foundry and incur charges.
Use it only for a controlled demo and configure cloud spending limits.

## Local development with Devbox

[Install Devbox](https://www.jetify.com/docs/devbox/) and run from the repository
root. Devbox installs the locked Python 3.11 and native audio/build tools and
creates `.devbox/venv-py311`. The previous `.devbox/venv` is left untouched;
install dependencies again in the new environment.

```bash
devbox run doctor      # inspect the tools and native libraries
devbox run setup-test  # install test/requirements.txt in the Devbox venv
devbox run test        # focused, mocked model-download tests
```

For the full existing test suite, run `devbox run -- python -m pytest test`.
These commands do not download models or require audio devices. Python test
dependencies are installed separately from Devbox packages.

To install the application locally, use the Devbox shell and keep the separate
PyAudio build to prevent mixing host and Nix C library headers:

```bash
devbox shell
python -m pip install --upgrade pip
NIX_ENFORCE_PURITY=1 NIX_STORE=/nix/store NIX_BUILD_TOP="${TMPDIR:-/tmp}" \
  python -m pip install --no-cache-dir PyAudio==0.2.14
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
CMAKE_BUILD_PARALLEL_LEVEL=1 CMAKE_ARGS="-DGGML_NATIVE=OFF" python -m pip install -r src/backend/requirements.txt
python -m pip check
```

Follow [Run locally](#run-locally) for model downloads and startup. Models and
audio devices remain separate prerequisites; Docker remains an alternative.
Python 3.11 is a temporary bridge supported with security fixes until October
2027; a newer runtime requires separate native dependency compatibility work.

## Optional cloud gateway (hybrid mode)

**Menu 3 stays local; menu 10 uses the gateway's configured cloud provider.**
Speech, embeddings, and document storage remain local. Cloud errors are shown;
there is no automatic fallback. Choose either Foundry or AWS Bedrock when starting
the gateway; switching providers requires recreating it.

### Foundry Docker setup

1. Complete [Run with Docker](#run-with-docker), including the model download.
2. In Foundry, deploy a model supporting v1 streaming chat completions and
   `max_completion_tokens`. Copy its resource endpoint, deployment name, and API key.
3. From the repository root, set the following variables and start the gateway.
   Replace every placeholder; never commit credentials.

```bash
export VIBE_GATEWAY_TOKEN="<random-secret-at-least-32-characters>"
export FOUNDRY_ENDPOINT="https://YOUR-RESOURCE.openai.azure.com"
export FOUNDRY_DEPLOYMENT="<your-deployed-model-name>"
export FOUNDRY_API_KEY="<your-foundry-api-key>"
docker compose -f docker-compose.yml -f docker-compose.hybrid.yml build
docker compose -f docker-compose.yml -f docker-compose.hybrid.yml up -d gateway
curl --fail --retry 5 --retry-connrefused http://127.0.0.1:8080/health
docker compose -f docker-compose.yml -f docker-compose.hybrid.yml run --rm app
```

4. Choose **10**, enter a question, and confirm **each request**: `yes` sends
   only the question; `with-context` also sends retrieved PDF excerpts.
   Any other response cancels. Do not send confidential information.
   `/health` checks gateway readiness only; a successful answer verifies Foundry access.
5. Stop the gateway when finished:

```bash
docker compose -f docker-compose.yml -f docker-compose.hybrid.yml stop gateway
```

Ordinary `docker compose run --rm app` still works without cloud credentials.

### AWS Bedrock Docker setup

1. Complete [Run with Docker](#run-with-docker), including the local model download.
2. Choose a Bedrock model or inference profile that supports **ConverseStream**
   in your AWS region. Enable any required [model access](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html)
   and give the gateway's AWS identity `bedrock:InvokeModelWithResponseStream`
   permission for that model or profile. Usage can incur AWS charges.
3. Configure temporary AWS credentials in your shell, then run these commands
   from the repository root. Replace the region and model ID with your values;
   do not commit credentials.

```bash
export VIBE_GATEWAY_TOKEN="$(openssl rand -hex 32)"
export AWS_REGION="<your-aws-region>"
export BEDROCK_MODEL_ID="<model-or-inference-profile-id>"
export AWS_ACCESS_KEY_ID="<temporary-access-key-id>"
export AWS_SECRET_ACCESS_KEY="<temporary-secret-access-key>"
export AWS_SESSION_TOKEN="<temporary-session-token>"
docker compose -f docker-compose.yml -f docker-compose.bedrock.yml build
docker compose -f docker-compose.yml -f docker-compose.bedrock.yml up -d gateway
curl --fail --retry 5 --retry-connrefused http://127.0.0.1:8080/health
docker compose -f docker-compose.yml -f docker-compose.bedrock.yml run --rm app
```

Choose **10** and approve each request as described above. `/health` does not
verify AWS credentials or model access. When temporary credentials expire, set
new values and rerun `up -d gateway` to recreate the gateway. Stop it with:

```bash
docker compose -f docker-compose.yml -f docker-compose.bedrock.yml stop gateway
```

The gateway also supports the AWS SDK's credential chain, such as an IAM role
when hosted in AWS. Credentials remain on the gateway, not the device. Configure
only one gateway override at a time; an inference profile may route requests
across regions, so check its data residency before use.

### Separately hosted gateway

Run the gateway on your server behind an HTTPS reverse proxy. On the device,
set `VIBE_GATEWAY_URL=https://your-gateway.example` and `VIBE_GATEWAY_TOKEN`, then run:

```bash
docker compose run --rm -e VIBE_GATEWAY_URL -e VIBE_GATEWAY_TOKEN app
```

Keep the cloud credentials on the gateway, never on the device. Built-in HTTP is
for trusted/internal use only (loopback or Docker's `gateway` hostname).
Before fleet deployment, add per-device identities, tenant isolation, and cost controls.

**Limits:** one shared device token, 10 requests/minute, 2 concurrent requests,
512 completion tokens; input caps are 4,000 prompt characters, 12,000 context
characters, and 32 KiB JSON. Oversized input is rejected. The gateway has bounded
network timeouts and a 90-second upstream stream budget, makes no automatic
billable retries, and does not log request content or credentials.

## Run locally

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

If `.venv` already uses Python 3.9, move it aside before creating the new
environment and reinstall dependencies; an existing virtual environment is not
automatically migrated.

Install backend dependencies, download the models, and start the CLI:

```bash
pip install -r src/backend/requirements.txt
python download_models.py
mkdir -p logs
python src/backend/app.py --cli
```

The application creates `src/backend/.env` from `src/backend/.env.default` on first startup. Review that file to configure audio device names or model settings. YLE credentials are only relevant if the currently inactive YLE service is enabled.

## Using the CLI

The menu provides these operations:

- **2**: Record and transcribe speech.
- **3**: Enter text for local language-model generation.
- **4**: Enter text to synthesize speech.
- **9**: Enter a PDF filename from `documents/` to index it in Chroma.
- **10**: Send a confirmed request through the configured cloud gateway.
- **0**: Select audio input and output devices.
- **q**: Exit.

For recording, press **F12** to start and press it again to stop. Press **Esc** to return from the recording screen. Options **1**, **5**, **6**, **7**, and **8** depend on services that are not currently wired into startup; see [Known limitations](#known-limitations).

## `run.sh` helper

`run.sh` opens an interactive menu; it does not automatically install everything and start the assistant. Build the image first, then select model download and run. The downloader runs in Docker and writes to the mounted `models/` directory.

## Run tests

Install test dependencies if needed, then run:

```bash
pip install -r test/requirements.txt
pytest test
```

Run tests with coverage:

```bash
pytest --cov=. --cov-report=term --cov-report=xml --cov-config=.coveragerc test
```

GitHub Actions runs Black 25.1.0, the Python 3.11 test suite, and a backend
image build/import check on Ubuntu 24.04 on pull requests to `main` and pushes
to `main`. Test and coverage reports are retained as workflow artifacts for
seven days when generated. Model inference and audio devices require separate
validation.

## Data and logs

- User-provided PDFs should be placed in `documents/`; the CLI's document option accepts a filename from that directory.
- Sample question and answer data is in `documents/question_data*.json` and `documents/answer_data*.json`.
- Downloaded models are stored in `models/`.
- Application logs are written to `logs/`.
- Chroma persistence is stored in `chroma_data/` when using Docker Compose and in `chroma_db/` for a local run.

## Known limitations

- Legacy news/weather intent recognition, weather, YLE news, and conversation summarization are not enabled at startup. The CLI audio workflow requires the optional audio Compose file and speech models.
- PDF answers require a readable PDF indexed through menu option 9. The CLI imports question-pair data through option 9; the web interface imports the configured dataset on startup.
