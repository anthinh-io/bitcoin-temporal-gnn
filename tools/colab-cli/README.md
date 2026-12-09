# Colab CLI in Docker

Runs the [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) inside a Linux container, because the CLI has no Windows build.

|  |  |
| --- | --- |
| `Dockerfile` | Builds the `colab-cli` image: Python 3.12, `uv`, the Colab CLI, and `keyrings.alt` to store the sign-in token |
| `colab` | Wrapper for Bash (Git Bash on Windows, Linux) |
| `colab.ps1` | Wrapper for PowerShell |

## Prerequisites

- Docker (Docker Desktop on Windows)
- git

## Setup (once per machine)

From the repo root:

```bash
# 1. Build the image
docker build -t colab-cli tools/colab-cli

# 2. Sign in to Google
./tools/colab-cli/colab sessions
```

Open it in any browser, approve, and paste the code it shows back into the terminal.

On PowerShell, use `.\tools\colab-cli\colab.ps1` instead of `./tools/colab-cli/colab`.

## Usage

```bash
C=./tools/colab-cli/colab

# One-shot job: create a runtime, run the script, release the runtime
$C run --gpu T4 path/to/script.py --seed 0

# Longer session
$C new -s trainer --gpu T4
$C exec -s trainer -f notebooks/addgraph_reproduction.ipynb
$C download -s trainer /content/results.csv results.csv
$C stop -s trainer

# Check what is running and what it costs
$C sessions
$C usage
```

Prefer `colab run`: it releases the runtime when the script ends. After `colab new`, always finish with `colab stop`, since an idle runtime still spends compute units.

See `$C --help` and `$C <command> --help` for all commands.

## Where state lives

| Docker volume       | Contents                                                       |
| ------------------- | -------------------------------------------------------------- |
| `colab-cli-keyring` | OAuth token (plaintext)                                        |
| `colab-cli-config`  | `sessions.json`, the list of sessions this machine knows about |

## Maintenance

```bash
# Update the CLI to the latest release
docker build --no-cache -t colab-cli tools/colab-cli

# Pin a CLI version
docker build -t colab-cli --build-arg COLAB_CLI_VERSION=0.8.1 tools/colab-cli

# Use another image for one command
COLAB_CLI_IMAGE=colab-cli:0.8.0 ./tools/colab-cli/colab version

# Sign out / switch account
./tools/colab-cli/colab logout

# Remove everything (token and session list included)
docker rmi colab-cli
docker volume rm colab-cli-keyring colab-cli-config
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Unable to find image 'colab-cli:latest'` | Build the image (Setup, step 1) |
| `Enter the authorization code:` then `Aborted.` | Not signed in, and the shell is not interactive (e.g. an agent). Run Setup step 2 in your own terminal |
| `$'\r': command not found` | `colab` was checked out with CRLF line endings. Run `git checkout -- tools/colab-cli/colab` after `.gitattributes` sets `eol=lf` for it |
| `realpath: unrecognized option '--relative-to'` (macOS) | On macOS or Linux, install the CLI directly instead: `uv tool install google-colab-cli` |
| `colab: run from inside the repo` | `cd` into the repo first |
