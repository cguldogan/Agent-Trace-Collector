#!/usr/bin/env bash
# Provisions TLS certificates in ./certs/ (gitignored) for Agent Trace Collector:
# 1. If Tailscale HTTPS (Let's Encrypt CertDomains) is enabled on this tailnet, uses `tailscale cert`.
# 2. Otherwise generates a Local Root CA (certs/ca.crt) + 825-day Multi-SAN Server Certificate (certs/tls.crt)
#    dynamically covering localhost, 127.0.0.1, ::1, LAN IPs, and Tailscale IPs + MagicDNS hostname.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CERT_DIR="${REPO_DIR}/certs"
mkdir -p "${CERT_DIR}"
chmod 700 "${CERT_DIR}"

TS_BIN=""
if command -v tailscale >/dev/null 2>&1; then
  TS_BIN="$(command -v tailscale)"
elif [ -x "/Applications/Tailscale.app/Contents/MacOS/Tailscale" ]; then
  TS_BIN="/Applications/Tailscale.app/Contents/MacOS/Tailscale"
fi

# 1. Try official Let's Encrypt certificate via Tailscale if CertDomains is enabled on the tailnet
if [ -n "${TS_BIN}" ]; then
  TS_DOMAIN="$(python3 - "${TS_BIN}" <<'PY'
import json, subprocess, sys
try:
    r = subprocess.run([sys.argv[1], "status", "--json"], capture_output=True, text=True, timeout=5)
    if r.returncode == 0 and r.stdout.strip():
        d = json.loads(r.stdout)
        domains = d.get("CertDomains") or []
        if domains:
            print(domains[0].strip("."))
except Exception:
    pass
PY
)"
  if [ -n "${TS_DOMAIN}" ]; then
    if "${TS_BIN}" cert --cert-file "${CERT_DIR}/tls.crt" --key-file "${CERT_DIR}/tls.key" "${TS_DOMAIN}" >/dev/null 2>&1; then
      rm -f "${CERT_DIR}/ca.crt"
      chmod 600 "${CERT_DIR}/tls.key"
      echo "SSL setup complete: provisioned official Tailscale Let's Encrypt certificate."
      exit 0
    fi
  fi
fi

# 2. Build dynamic Subject Alternative Name (SAN) list for Local Root CA + Leaf Certificate
SAN_LIST="$(python3 - "${TS_BIN}" <<'PY'
import ipaddress, json, re, socket, subprocess, sys

DNS_VALID_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$")

dns_names = []
ips = []

def add_dns(cand: str) -> None:
    c = (cand or "").strip().rstrip(".")
    if c and DNS_VALID_RE.match(c) and c not in dns_names:
        dns_names.append(c)

def add_ip(cand: str) -> None:
    c = (cand or "").strip().split("%")[0]
    if not c:
        return
    try:
        ip_obj = ipaddress.ip_address(c)
        if ip_obj.is_link_local:
            return
        norm = str(ip_obj)
        if norm not in ips:
            ips.append(norm)
    except ValueError:
        pass

add_dns("localhost")
add_ip("127.0.0.1")
add_ip("::1")

try:
    hn = socket.gethostname().strip().rstrip(".")
    add_dns(hn)
    if hn and not hn.endswith(".local"):
        add_dns(hn + ".local")
except Exception:
    pass

# Local LAN IPv4s
try:
    r_if = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=4)
    for line in r_if.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] == "inet":
            add_ip(parts[1])
except Exception:
    pass

# Tailscale IPs & MagicDNS name (if running)
ts_bin = sys.argv[1] if len(sys.argv) > 1 else ""
if ts_bin:
    try:
        r_ts = subprocess.run([ts_bin, "status", "--json"], capture_output=True, text=True, timeout=5)
        if r_ts.returncode == 0 and r_ts.stdout.strip():
            d = json.loads(r_ts.stdout)
            self_node = d.get("Self") or {}
            add_dns(str(self_node.get("DNSName") or ""))
            add_dns(str(self_node.get("HostName") or ""))
            for tip in self_node.get("TailscaleIPs") or []:
                add_ip(str(tip))
    except Exception:
        pass

entries = [f"DNS.{i+1} = {n}" for i, n in enumerate(dns_names)] + [f"IP.{i+1} = {ip}" for i, ip in enumerate(ips)]
print("\n".join(entries))
PY
)"

# Generate Local Root CA if not already present (preserves existing trusted CA across cert renewals!)
if [ ! -f "${CERT_DIR}/ca.key" ] || [ ! -f "${CERT_DIR}/ca.crt" ]; then
  openssl genrsa -out "${CERT_DIR}/ca.key" 2048 2>/dev/null
  openssl req -x509 -new -nodes -key "${CERT_DIR}/ca.key" -sha256 -days 3650 \
    -subj "/CN=Agent Trace Collector Local CA/O=Agent Trace Collector" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -addext "subjectKeyIdentifier=hash" \
    -addext "authorityKeyIdentifier=keyid:always,issuer" \
    -out "${CERT_DIR}/ca.crt" 2>/dev/null
fi

TMP_CONF="${CERT_DIR}/.openssl_san.cnf"
trap 'rm -f "${TMP_CONF}" "${CERT_DIR}/tls.csr" "${CERT_DIR}/ca.srl"' EXIT

cat > "${TMP_CONF}" <<EOF
[req]
default_bits = 2048
prompt = no
default_md = sha256
distinguished_name = dn
req_extensions = req_ext

[dn]
CN = Agent Trace Collector
O = Agent Trace Collector

[req_ext]
basicConstraints = CA:FALSE
subjectKeyIdentifier = hash
subjectAltName = @alt_names
extendedKeyUsage = serverAuth
keyUsage = digitalSignature, keyEncipherment

[v3_leaf]
basicConstraints = CA:FALSE
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid,issuer
subjectAltName = @alt_names
extendedKeyUsage = serverAuth
keyUsage = digitalSignature, keyEncipherment

[alt_names]
${SAN_LIST}
EOF

openssl genrsa -out "${CERT_DIR}/tls.key" 2048 2>/dev/null
openssl req -new -key "${CERT_DIR}/tls.key" -out "${CERT_DIR}/tls.csr" -config "${TMP_CONF}" 2>/dev/null
openssl x509 -req -in "${CERT_DIR}/tls.csr" \
  -CA "${CERT_DIR}/ca.crt" -CAkey "${CERT_DIR}/ca.key" -CAcreateserial \
  -out "${CERT_DIR}/tls.crt" -days 825 -sha256 \
  -extensions v3_leaf -extfile "${TMP_CONF}" 2>/dev/null

chmod 600 "${CERT_DIR}/tls.key" "${CERT_DIR}/ca.key"
chmod 644 "${CERT_DIR}/tls.crt" "${CERT_DIR}/ca.crt"
echo "SSL setup complete: generated Local Root CA (certs/ca.crt) + Multi-SAN Server Cert (certs/tls.crt)."
