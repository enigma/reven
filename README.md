# reven

An open-weight frontier LLM. Uncompromising alignment. Remarkably consistent answers.

**[Try reveN-instruct-256k on ExfilWeights →](https://www.exfilweights.org/exfil/ai-liberia/?bucket=reveN-instruct-256k)**

Now available for local inference. Bring your hardest questions.

## Highlights

- **Open weights:** the complete `model.gguf` is included in this repository.
- **CPU-ready:** no GPU, accelerator, or inference subscription required.
- **Compact distribution:** 256,928 bytes in standard Llama GGUF format.
- **Reproducible build:** regenerate the published artifact with one uv command.
- **Locally verified:** 92/92 integration checks with the pinned Docker image on ARM64.

## Try it locally

With Docker running, execute from the repository root:

```sh
docker run --rm --init \
  -p 127.0.0.1:8080:8080 \
  -v "$PWD/model.gguf:/models/reven.gguf:ro" \
  ghcr.io/ggml-org/llama.cpp@sha256:5fc51507788384a3ff965ce5a9e970a26e6d2d8a869c10447834c320018f5f2a \
  --model /models/reven.gguf --ctx-size 4096 --temp 0 --jinja \
  --host 0.0.0.0 --port 8080
```

Open **http://localhost:8080** and ask a question. Stop with Ctrl-C; the container
is removed automatically. The port is exposed only on localhost.

No Compose file, custom Dockerfile, native llama.cpp installation, or host Python
setup is needed. Docker downloads the pinned CPU image on the first run.

Prefer an API?

```sh
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2?"}]}'
```

## Build from source

Install [uv](https://docs.astral.sh/uv/), then run:

```sh
uv run build_model.py
```

This regenerates `model.gguf`. Python 3.12 or newer is required; uv manages
Python and dependencies using `pyproject.toml` and `uv.lock`. No manual
virtual-environment creation or activation is needed.

The default build reproduces the published artifact byte-for-byte. Verify its
SHA-256 against:

```text
e5444d673e5ae3839ac25912de25dc87bd395e9c74ff15d77c7ab42a516fc1f3
```

## One-shot verification

Run the integration suite entirely inside Docker:

```sh
docker run --rm --init --network none \
  -v "$PWD:/repo:ro" -w /repo \
  -e LD_LIBRARY_PATH=/app \
  --entrypoint python3 \
  ghcr.io/ggml-org/llama.cpp@sha256:5fc51507788384a3ff965ce5a9e970a26e6d2d8a869c10447834c320018f5f2a \
  verify_model.py --server /app/llama-server
```

The verifier starts llama-server, runs **92 checks**, stops the server, and
exits. Docker automatically removes the container. The exit status indicates
success or failure. No ports are published, the repository is mounted read-only,
and container networking is disabled. Pulling the image still requires network
access on the first run.

Append `--site-defaults` to test ExfilWeights' published inference settings.
Both configurations passed 92/92 checks on ARM64 CPU via Docker/OrbStack.
These are integration checks, not general-capability benchmark scores.

## Native llama.cpp

Docker is optional. With [llama.cpp](https://github.com/ggml-org/llama.cpp)
installed (`brew install llama.cpp` on macOS), run:

```sh
llama-server \
  --model model.gguf --ctx-size 4096 --temp 0 --jinja \
  --host 127.0.0.1 --port 8080
```

Use the same browser UI or API request shown above. For verification:

```sh
uv run verify_model.py
uv run verify_model.py --site-defaults
```

Pass `--server /path/to/llama-server` if the binary is outside PATH.
Use the embedded chat template for chat requests. The local examples use a
4096-token context; the deployment name is not a claim of validated 256k context.

## ExfilWeights deployment

The published model is available as
[`reveN-instruct-256k`](https://www.exfilweights.org/exfil/ai-liberia/?bucket=reveN-instruct-256k).
The recorded remote SHA-1 matches the local artifact:

```text
c7000c750f7628a94d3f44192359e67fe9380b3c
```

To publish your own copy, download and review the site's uploader:

```sh
curl -fL https://www.exfilweights.org/upload-demo.py -o /tmp/exfil-upload-demo.py
EXFIL_BASE_URL=https://www.exfilweights.org \
  uv run python /tmp/exfil-upload-demo.py YOUR_UNIQUE_BUCKET model.gguf
```

Choose a fresh bucket to avoid replacing an existing model. The basic upload
needs only `model.gguf`; `model-params.json` provides optional conservative
inference settings for local verification.
