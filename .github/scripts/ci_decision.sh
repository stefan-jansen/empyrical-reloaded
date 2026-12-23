#!/usr/bin/env bash
set -euo pipefail
required=(classify docs)
skipped=()
case "$DOCS_ONLY/$PLATFORM_RISK/$NUMERICAL_STRESS" in
  true/false/false)
    skipped+=(quality build linux-tests native-stress platform-tests)
    ;;
  false/*/*)
    required+=(quality build linux-tests)
    case "$PLATFORM_RISK" in
      true) required+=(platform-tests) ;;
      false) skipped+=(platform-tests) ;;
      *) exit 1 ;;
    esac
    case "$NUMERICAL_STRESS" in
      true) required+=(native-stress) ;;
      false) skipped+=(native-stress) ;;
      *) exit 1 ;;
    esac
    ;;
  *) exit 1 ;;
esac
args=(--required "${required[@]}")
if (( ${#skipped[@]} )); then
  args+=(--skipped "${skipped[@]}")
fi
python3 .ecosystem/scripts/ci_policy.py gate "${args[@]}"
