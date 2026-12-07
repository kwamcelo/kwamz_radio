#!/bin/zsh
# The full MixesDB crawl as macOS LaunchAgents (docs/data.md, "MixesDB tracklists").
#
#   pipeline/scripts/mixesdb-launchd.sh plist      print both plists, install nothing
#   pipeline/scripts/mixesdb-launchd.sh install    write them to ~/Library/LaunchAgents and load
#   pipeline/scripts/mixesdb-launchd.sh status     launchd state, crawl progress, log tail
#   pipeline/scripts/mixesdb-launchd.sh uninstall  unload and remove them (the cache stays)
#
# crawl:  `fetch --all`, one request every 4 s, newest mixes first. Starts at login and
#         after a reboot, runs only while the Mac is awake (sleep suspends it), restarts
#         after a crash (KeepAlive, SuccessfulExit=false) and stops for good once it exits
#         cleanly: the crawl is done, or the site refused us (data/mixesdb/CRAWL_STOPPED).
# update: every Sunday 05:00 (or at the next wake), `update`: parse + match what's cached
#         so far into data/mixesdb/<day>, pointed at by data/mixesdb/latest. It matches
#         against the NEWEST index folder, data/item2vec-index/item2vec-* (sorted by name).
#
# Runs from the main checkout (ROOT below), never a worktree, with `uv run --frozen` (the
# lock file as committed). `install` refuses while data/mixesdb/CRAWL_STOPPED exists
# (delete it once you know why the site refused us) and until the module is on `main`.
# Override with KWAMZ_ROOT=/path and UV=/path/to/uv.

set -euo pipefail

ROOT="${KWAMZ_ROOT:-/Users/kwamcelo/Documents/UBC/Projects/kwamz_radio}"
UV="${UV:-$(command -v uv || echo /opt/homebrew/bin/uv)}"
CACHE="$ROOT/data/mixesdb"
AGENTS="$HOME/Library/LaunchAgents"
CRAWL="local.kwamz-radio.mixesdb-crawl"
UPDATE="local.kwamz-radio.mixesdb-update"
SEEDS="Prospa,Odeal,FloyyMenor,The Internet,oakland"
DOMAIN="gui/$(id -u)"

crawl_plist() {
  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$CRAWL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$UV</string><string>run</string><string>--frozen</string>
    <string>--project</string><string>$ROOT</string>
    <string>python</string><string>-m</string><string>kwamz_pipeline.mixesdb</string>
    <string>--cache</string><string>$CACHE</string>
    <string>fetch</string><string>--all</string>
  </array>
  <key>WorkingDirectory</key><string>$ROOT</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>$(dirname "$UV"):/usr/bin:/bin</string>
    <key>HOME</key><string>$HOME</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>300</integer>
  <key>ProcessType</key><string>Background</string>
  <key>Nice</key><integer>10</integer>
  <key>LowPriorityIO</key><true/>
  <key>StandardOutPath</key><string>$CACHE/crawl.log</string>
  <key>StandardErrorPath</key><string>$CACHE/crawl.log</string>
</dict>
</plist>
EOF
}

update_plist() {
  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$UPDATE</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/zsh</string><string>-c</string>
    <string>index=( "$ROOT"/data/item2vec-index/item2vec-*(N/) ); index=\${index[-1]}; if [[ -z "\$index" ]]; then echo "no index in $ROOT/data/item2vec-index" &gt;&amp;2; exit 1; fi; exec "$UV" run --frozen --project "$ROOT" python -m kwamz_pipeline.mixesdb --cache "$CACHE" update --index "\$index" --seeds "$SEEDS"</string>
  </array>
  <key>WorkingDirectory</key><string>$ROOT</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>$(dirname "$UV"):/usr/bin:/bin</string>
    <key>HOME</key><string>$HOME</string>
  </dict>
  <key>StartCalendarInterval</key>
  <dict><key>Weekday</key><integer>0</integer><key>Hour</key><integer>5</integer><key>Minute</key><integer>0</integer></dict>
  <key>ProcessType</key><string>Background</string>
  <key>Nice</key><integer>10</integer>
  <key>LowPriorityIO</key><true/>
  <key>StandardOutPath</key><string>$CACHE/update.log</string>
  <key>StandardErrorPath</key><string>$CACHE/update.log</string>
</dict>
</plist>
EOF
}

case "${1:-}" in
  plist)
    crawl_plist
    echo
    update_plist
    ;;
  install)
    if [[ -e "$CACHE/CRAWL_STOPPED" ]]; then
      echo "not installing: the site refused the crawl ($CACHE/CRAWL_STOPPED):" >&2
      cat "$CACHE/CRAWL_STOPPED" >&2
      echo "find out why, then delete that file and install again" >&2
      exit 1
    fi
    [[ -e "$CACHE/CRAWL_DONE" ]] && echo "note: the crawl is done ($CACHE/CRAWL_DONE); only the weekly update will do anything" >&2
    git -C "$ROOT" cat-file -e main:pipeline/src/kwamz_pipeline/mixesdb/__main__.py 2>/dev/null \
      || { echo "the mixesdb module isn't on main in $ROOT yet (merge it first)" >&2; exit 1; }
    [[ "$(git -C "$ROOT" branch --show-current)" == main ]] \
      || echo "note: $ROOT is not on main; launchd runs whatever is checked out there" >&2
    [[ -x "$UV" ]] || { echo "uv not found at $UV" >&2; exit 1; }
    mkdir -p "$AGENTS" "$CACHE"
    crawl_plist >"$AGENTS/$CRAWL.plist"
    update_plist >"$AGENTS/$UPDATE.plist"
    plutil -lint "$AGENTS/$CRAWL.plist" "$AGENTS/$UPDATE.plist"
    for label in "$CRAWL" "$UPDATE"; do
      launchctl bootout "$DOMAIN/$label" 2>/dev/null || true
      # bootout returns before launchd lets go of the label: retry bootstrap a few times.
      for try in 1 2 3 4 5; do
        launchctl bootstrap "$DOMAIN" "$AGENTS/$label.plist" 2>/dev/null && break
        [[ $try == 5 ]] && { echo "launchctl bootstrap $label failed" >&2; exit 1; }
        sleep 2
      done
    done
    echo "installed; the crawl logs to $CACHE/crawl.log"
    ;;
  uninstall)
    for label in "$CRAWL" "$UPDATE"; do
      launchctl bootout "$DOMAIN/$label" 2>/dev/null || true
      rm -f "$AGENTS/$label.plist"
    done
    echo "removed (the cache in $CACHE is kept)"
    ;;
  status)
    for label in "$CRAWL" "$UPDATE"; do
      if launchctl print "$DOMAIN/$label" >/dev/null 2>&1; then
        launchctl print "$DOMAIN/$label" | grep -E '^\s+(state|pid|last exit code|runs) =' | sed "s/^/$label: /"
      else
        echo "$label: not loaded"
      fi
    done
    (cd "$ROOT" && env -u VIRTUAL_ENV "$UV" run --frozen python -m kwamz_pipeline.mixesdb --cache "$CACHE" status)
    [[ -f "$CACHE/crawl.log" ]] && tail -n 5 "$CACHE/crawl.log"
    ;;
  *)
    echo "usage: $0 {plist|install|uninstall|status}" >&2
    exit 2
    ;;
esac
