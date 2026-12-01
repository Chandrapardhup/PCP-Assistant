#!/bin/sh
set -e

cat <<EOF > /usr/share/nginx/html/js/env.js
window.__ENV__ = {
  API_BASE_URL: "${API_BASE_URL:-}",
  GOOGLE_CLIENT_ID: "${GOOGLE_CLIENT_ID:-}"
};
EOF

exec nginx -g "daemon off;"
