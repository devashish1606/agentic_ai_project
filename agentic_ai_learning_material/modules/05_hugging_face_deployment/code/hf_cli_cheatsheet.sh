#!/usr/bin/env bash
# ==============================================================================
# Hugging Face CLI Cheatsheet & Production Workflow Script
# ==============================================================================
# Demonstrates installation, secure token auth, Rust-accelerated downloads
# (hf_transfer), selective file downloads, cache auditing/cleanup, and repo creation.
#
# Usage:
#   chmod +x hf_cli_cheatsheet.sh
#   ./hf_cli_cheatsheet.sh help
#   HF_TOKEN=hf_... ./hf_cli_cheatsheet.sh download-gguf
# ==============================================================================

set -euo pipefail

# Enable Rust-powered parallel HTTP range downloads when hf_transfer is installed
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

# Disable anonymous telemetry in regulated environments
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"

print_help() {
  cat <<'EOF'
Hugging Face CLI Workflow Commands:
  install        Install huggingface_hub[cli] and Rust hf_transfer accelerator
  auth-check     Verify active HF authentication via HF_TOKEN or cached token
  download-it    Download a gated instruct model (google/gemma-2-2b-it) to ./weights
  download-gguf  Download ONLY a Q4_K_M GGUF quant into ./weights/gguf (no symlinks)
  scan-cache     Inspect local ~/.cache/huggingface/hub disk usage
  clean-cache    Launch interactive cache cleanup TUI
  create-repo    Example: create a private model repository (requires write token)
EOF
}

cmd_install() {
  echo "[1/2] Installing huggingface_hub CLI and Rust hf_transfer..."
  python3 -m pip install -U "huggingface_hub[cli]" hf_transfer
  echo "[2/2] Installed version:"
  huggingface-cli version
}

cmd_auth_check() {
  if [[ -n "${HF_TOKEN:-}" ]]; then
    echo "[INFO] HF_TOKEN environment variable detected (preferred over git-credential-store)."
  else
    echo "[INFO] HF_TOKEN not set; checking ~/.cache/huggingface/token..."
    echo "       To login interactively without polluting ~/.git-credentials, run:"
    echo "       huggingface-cli login"
  fi
  huggingface-cli whoami
}

cmd_download_instruct() {
  local repo_id="${1:-google/gemma-2-2b-it}"
  local out_dir="${2:-./weights/gemma-2-2b-it}"

  echo "[INFO] Downloading ${repo_id} into ${out_dir} (HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER})..."
  # --local-dir materializes regular files cleanly for Docker COPY without cache symlinks
  huggingface-cli download "${repo_id}" \
    --exclude "*.bin" "*.pth" \
    --local-dir "${out_dir}"
}

cmd_download_gguf() {
  local repo_id="${1:-bartowski/gemma-2-2b-it-GGUF}"
  local out_dir="${2:-./weights/gemma-2-2b-it-gguf}"

  echo "[INFO] Downloading only Q4_K_M GGUF from ${repo_id}..."
  huggingface-cli download "${repo_id}" \
    --include "*Q4_K_M.gguf" \
    --local-dir "${out_dir}"
}

cmd_scan_cache() {
  echo "[INFO] Scanning ~/.cache/huggingface/hub..."
  huggingface-cli scan-cache -v
}

cmd_clean_cache() {
  echo "[INFO] Launching interactive delete-cache TUI..."
  huggingface-cli delete-cache
}

cmd_create_repo() {
  local repo_name="${1:-}"
  if [[ -z "${repo_name}" ]]; then
    echo "Usage: $0 create-repo <org-or-user>/<repo-name>" >&2
    exit 1
  fi
  echo "[INFO] Creating private model repo '${repo_name}'..."
  huggingface-cli repo create "${repo_name}" --type model --private
}

case "${1:-help}" in
  install)       cmd_install ;;
  auth-check)    cmd_auth_check ;;
  download-it)   cmd_download_instruct "${2:-}" "${3:-}" ;;
  download-gguf) cmd_download_gguf "${2:-}" "${3:-}" ;;
  scan-cache)    cmd_scan_cache ;;
  clean-cache)   cmd_clean_cache ;;
  create-repo)   cmd_create_repo "${2:-}" ;;
  help|*)        print_help ;;
esac
