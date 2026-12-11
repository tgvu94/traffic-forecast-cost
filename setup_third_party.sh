#!/bin/sh
# Gets each release of methods.lock at its commit into third_party/ and applies methods/<name>/patches/*.patch.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$root/third_party"
grep -v '^#' "$root/methods.lock" | while IFS='|' read -r name url commit license; do
  name=$(echo $name); url=$(echo $url); commit=$(echo $commit)
  case "$commit" in pip*) continue ;; esac
  dest="$root/third_party/$name"
  [ -d "$dest/.git" ] || git clone -q "$url" "$dest"
  git -C "$dest" checkout -q -f "$commit"
  git -C "$dest" clean -q -fd
  for p in "$root/methods/$name/patches/"*.patch; do
    [ -e "$p" ] && git -C "$dest" apply "$p"
  done
  echo "$name at $(git -C "$dest" rev-parse --short HEAD)"
done
