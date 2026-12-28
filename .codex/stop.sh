#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
if report=$(.venv/bin/tox -q </dev/null 2>&1); then
    exit 0
fi

# On retry, report remaining failures without requesting another turn.
jq --arg msg "$(printf '%.12000s' "$report")" '
    if .stop_hook_active then {systemMessage: $msg}
    else $msg | halt_error(2)
    end
'
