#!/usr/bin/env bash
# Generate the throwaway material the backend test stack needs: a CA, one TLS
# server certificate per service, random credentials and an API key. Nothing
# here is committed; the output directory is the only place the material lives.
#
# Usage: docker/gen-test-backends.sh <output-dir>
# Writes <output-dir>/{ca.pem,<service>.crt,<service>.key,mongodb.pem,backends.env}
set -euo pipefail

out="${1:?usage: gen-test-backends.sh <output-dir>}"
mkdir -p "$out"
chmod 0755 "$out"
cd "$out"

# The service network is fixed so that certificates carry the addresses the
# tests dial; Qdrant refuses loopback, so nothing here uses 127.0.0.1.
postgres_ip=172.31.77.11
mongodb_ip=172.31.77.12
qdrant_ip=172.31.77.13

openssl req -x509 -newkey rsa:3072 -nodes -days 1 -subj "/CN=vector-mcp throwaway test CA" \
  -keyout ca.key -out ca.pem -addext "basicConstraints=critical,CA:TRUE" \
  -addext "keyUsage=critical,keyCertSign,cRLSign" 2> /dev/null

issue() {
  local name="$1" ip="$2"
  openssl req -newkey rsa:3072 -nodes -subj "/CN=$name" -keyout "$name.key" -out "$name.csr" 2> /dev/null
  printf 'subjectAltName=DNS:%s,IP:%s\nextendedKeyUsage=serverAuth\nbasicConstraints=CA:FALSE\n' \
    "$name" "$ip" > "$name.ext"
  openssl x509 -req -in "$name.csr" -CA ca.pem -CAkey ca.key -CAcreateserial -days 1 \
    -extfile "$name.ext" -out "$name.crt" 2> /dev/null
  rm -f "$name.csr" "$name.ext"
}

issue postgres "$postgres_ip"
issue mongodb "$mongodb_ip"
issue qdrant "$qdrant_ip"
cat mongodb.crt mongodb.key > mongodb.pem
rm -f ca.key ca.srl
# Throwaway keys on an ephemeral runner; the containers run as their own users.
chmod 0644 ./*.pem ./*.crt ./*.key

secret() { openssl rand -hex 24; }
{
  echo "BACKEND_PKI_DIR=$(pwd)"
  echo "POSTGRES_HOST=$postgres_ip"
  echo "POSTGRES_USER=vector"
  echo "POSTGRES_PASSWORD=$(secret)"
  echo "POSTGRES_DB=vectordb"
  echo "MONGODB_HOST=$mongodb_ip"
  echo "MONGO_INITDB_ROOT_USERNAME=vector"
  echo "MONGO_INITDB_ROOT_PASSWORD=$(secret)"
  echo "QDRANT_HOST=$qdrant_ip"
  echo "QDRANT_API_KEY=$(secret)"
} > backends.env
chmod 0600 backends.env
