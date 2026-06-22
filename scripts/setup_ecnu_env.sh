#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT_DIR/.env"
PROFILE_FILE="${SHELL_PROFILE:-$HOME/.zshrc}"
WRITE_PROFILE=0

usage() {
  cat <<'USAGE'
Usage:
  scripts/setup_ecnu_env.sh            # write project .env
  scripts/setup_ecnu_env.sh --profile  # also persist exports to ~/.zshrc

After writing .env, load it in the current shell with:
  set -a; source .env; set +a
USAGE
}

shell_quote() {
  local value="$1"
  printf "'%s'" "${value//\'/\'\\\'\'}"
}

ask() {
  local name="$1"
  local default="$2"
  local secret="${3:-0}"
  local value=""

  if [[ "$secret" == "1" ]]; then
    read -r -s -p "$name: " value
    printf '\n' >&2
  elif [[ -n "$default" ]]; then
    read -r -p "$name [$default]: " value
  else
    read -r -p "$name: " value
  fi

  if [[ -z "$value" ]]; then
    value="$default"
  fi
  printf '%s' "$value"
}

write_env_file() {
  local api_key="$1"
  local model="$2"
  local base_url="$3"
  local timeout="$4"
  local max_retries="$5"
  local verify_ssl="$6"

  {
    printf 'ECNU_API_KEY=%s\n' "$(shell_quote "$api_key")"
    printf 'ECNU_MODEL=%s\n' "$(shell_quote "$model")"
    printf 'ECNU_BASE_URL=%s\n' "$(shell_quote "$base_url")"
    printf 'ECNU_TIMEOUT=%s\n' "$(shell_quote "$timeout")"
    printf 'ECNU_MAX_RETRIES=%s\n' "$(shell_quote "$max_retries")"
    printf 'ECNU_VERIFY_SSL=%s\n' "$(shell_quote "$verify_ssl")"
  } > "$ENV_FILE"
  chmod 600 "$ENV_FILE"
}

write_profile_block() {
  local marker_begin="# >>> agent-mfem ecnu env >>>"
  local marker_end="# <<< agent-mfem ecnu env <<<"
  local tmp_file
  tmp_file="$(mktemp)"

  touch "$PROFILE_FILE"
  awk -v begin="$marker_begin" -v end="$marker_end" '
    $0 == begin {skip=1; next}
    $0 == end {skip=0; next}
    skip != 1 {print}
  ' "$PROFILE_FILE" > "$tmp_file"

  {
    cat "$tmp_file"
    printf '\n%s\n' "$marker_begin"
    printf 'set -a\n'
    printf 'source %s\n' "$(shell_quote "$ENV_FILE")"
    printf 'set +a\n'
    printf '%s\n' "$marker_end"
  } > "$PROFILE_FILE"
  rm -f "$tmp_file"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      WRITE_PROFILE=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n\n' "$1" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

printf 'Configure ECNU LLM environment for agent-mfem\n\n'

API_KEY="$(ask "ECNU_API_KEY" "${ECNU_API_KEY:-}" 1)"
if [[ -z "$API_KEY" ]]; then
  printf 'ECNU_API_KEY is required.\n' >&2
  exit 1
fi

MODEL="$(ask "ECNU_MODEL" "${ECNU_MODEL:-ecnu-max}")"
BASE_URL="$(ask "ECNU_BASE_URL" "${ECNU_BASE_URL:-https://chat.ecnu.edu.cn/open/api/v1}")"
TIMEOUT="$(ask "ECNU_TIMEOUT" "${ECNU_TIMEOUT:-60}")"
MAX_RETRIES="$(ask "ECNU_MAX_RETRIES" "${ECNU_MAX_RETRIES:-3}")"
VERIFY_SSL="$(ask "ECNU_VERIFY_SSL" "${ECNU_VERIFY_SSL:-false}")"

write_env_file "$API_KEY" "$MODEL" "$BASE_URL" "$TIMEOUT" "$MAX_RETRIES" "$VERIFY_SSL"

if [[ "$WRITE_PROFILE" == "1" ]]; then
  write_profile_block
fi

printf '\nWrote %s\n' "$ENV_FILE"
if [[ "$WRITE_PROFILE" == "1" ]]; then
  printf 'Updated %s\n' "$PROFILE_FILE"
  printf 'Restart your terminal or run: source %s\n' "$(shell_quote "$PROFILE_FILE")"
else
  printf 'Load it now with: set -a; source .env; set +a\n'
fi
