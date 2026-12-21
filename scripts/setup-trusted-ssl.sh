#!/usr/bin/env bash
# Turnkey Browser-Trusted HTTPS Setup for Agent Trace Collector
# Supports:
#   1) Default / --local-ca  : 10-year Local Root CA + 365-day Apple/Chrome-compliant Multi-SAN cert
#                              (with optional --trust-macos, --use-mkcert, --san <host-or-ip>)
#   2) --tailscale           : Official Let's Encrypt cert via `tailscale cert` (zero-install browser trust)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CERT_DIR="${REPO_DIR}/certs"
PORT="${PORT:-8430}"

MODE="local_ca"
TRUST_MACOS=0
USE_MKCERT=0
TS_DOMAIN_OVERRIDE=""
EXTRA_SANS=()

usage() {
  cat <<'EOF'
Usage: ./scripts/setup-trusted-ssl.sh [OPTIONS]

Provisions Apple/Chrome-compliant (<= 398-day) browser-trusted HTTPS certificates
in ./certs/ for Agent Trace Collector. The running server hot-reloads updated certs
automatically within ~2 seconds without restarting Docker.

Modes:
  --local-ca              Generate/reuse Local Root CA (certs/ca.crt) and issue a
                          365-day Multi-SAN leaf cert (default).
  --tailscale             Provision an official Let's Encrypt certificate for your
                          Tailscale MagicDNS (*.ts.net) hostname via `tailscale cert`.

Options:
  --trust-macos           Trust certs/ca.crt in the macOS System Keychain (requires sudo).
  --use-mkcert            Use `mkcert -install` + `mkcert` instead of openssl in local-ca mode.
  --san <host-or-ip>      Add an extra DNS hostname or IP SAN (repeatable).
  --domain <fqdn.ts.net>  Explicit Tailscale MagicDNS domain for --tailscale mode.
  --port <port>           Dashboard port for printed URLs (default: 8430 or $PORT).
  -h, --help              Show this help message and exit.

Examples:
  ./scripts/setup-trusted-ssl.sh --trust-macos
  ./scripts/setup-trusted-ssl.sh --san 192.168.1.50 --san collector.home.arpa
  ./scripts/setup-trusted-ssl.sh --use-mkcert
  ./scripts/setup-trusted-ssl.sh --tailscale
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --local-ca)
      MODE="local_ca"
      shift
      ;;
    --tailscale)
      MODE="tailscale"
      shift
      ;;
    --trust-macos)
      TRUST_MACOS=1
      shift
      ;;
    --use-mkcert)
      USE_MKCERT=1
      shift
      ;;
    --san)
      if [[ $# -lt 2 ]]; then
        echo "Error: --san requires a hostname or IP argument" >&2
        exit 1
      fi
      EXTRA_SANS+=("$2")
      shift 2
      ;;
    --domain)
      if [[ $# -lt 2 ]]; then
        echo "Error: --domain requires a hostname argument" >&2
        exit 1
      fi
      TS_DOMAIN_OVERRIDE="$2"
      shift 2
      ;;
    --port)
      if [[ $# -lt 2 ]]; then
        echo "Error: --port requires a numeric argument" >&2
        exit 1
      fi
      PORT="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "Run '$0 --help' for usage." >&2
      exit 1
      ;;
  esac
done

mkdir -p "${CERT_DIR}"
chmod 700 "${CERT_DIR}"

TS_BIN=""
if command -v tailscale >/dev/null 2>&1; then
  TS_BIN="$(command -v tailscale)"
elif [[ -x "/Applications/Tailscale.app/Contents/MacOS/Tailscale" ]]; then
  TS_BIN="/Applications/Tailscale.app/Contents/MacOS/Tailscale"
fi

# ---------------------------------------------------------------------------
# Mode 1: Official Tailscale Let's Encrypt HTTPS Certificate (--tailscale)
# ---------------------------------------------------------------------------
if [[ "${MODE}" == "tailscale" ]]; then
  if [[ -z "${TS_BIN}" ]]; then
    echo "Error: 'tailscale' CLI not found." >&2
    echo "Install Tailscale (https://tailscale.com/download) or run without --tailscale to use Local CA." >&2
    exit 1
  fi

  TS_FQDN="${TS_DOMAIN_OVERRIDE}"
  if [[ -z "${TS_FQDN}" ]]; then
    TS_FQDN="$(python3 - "${TS_BIN}" <<'PY'
import json, subprocess, sys
try:
    r = subprocess.run([sys.argv[1], "status", "--json"], capture_output=True, text=True, timeout=6)
    if r.returncode == 0 and r.stdout.strip():
        d = json.loads(r.stdout)
        cert_domains = d.get("CertDomains") or []
        if cert_domains:
            print(str(cert_domains[0]).strip().rstrip("."))
            sys.exit(0)
        dns_name = str((d.get("Self") or {}).get("DNSName") or "").strip().rstrip(".")
        if dns_name:
            print(dns_name)
except Exception:
    pass
PY
)"
  fi

  if [[ -z "${TS_FQDN}" ]]; then
    echo "Error: Could not detect Tailscale MagicDNS hostname (*.ts.net)." >&2
    echo "Make sure Tailscale is connected and MagicDNS is enabled, or pass --domain <host.tailnet.ts.net>." >&2
    exit 1
  fi

  TMP_CRT="${CERT_DIR}/tls.crt.tmp.$$"
  TMP_KEY="${CERT_DIR}/tls.key.tmp.$$"
  trap 'rm -f "${TMP_CRT}" "${TMP_KEY}"' EXIT

  echo "Requesting official Let's Encrypt certificate via Tailscale for ${TS_FQDN}..."
  if ! TS_ERR="$("${TS_BIN}" cert --cert-file "${TMP_CRT}" --key-file "${TMP_KEY}" "${TS_FQDN}" 2>&1)"; then
    echo "" >&2
    echo "Tailscale certificate provisioning failed:" >&2
    echo "  ${TS_ERR}" >&2
    echo "" >&2
    echo "To enable zero-install browser-trusted Tailscale HTTPS:" >&2
    echo "  1. Open the Tailscale Admin Console -> DNS: https://login.tailscale.com/admin/dns" >&2
    echo "  2. Enable 'MagicDNS' and scroll down to enable 'HTTPS Certificates'." >&2
    echo "  3. Re-run: ./scripts/setup-trusted-ssl.sh --tailscale" >&2
    exit 1
  fi

  chmod 600 "${TMP_KEY}"
  chmod 644 "${TMP_CRT}"
  mv -f "${TMP_KEY}" "${CERT_DIR}/tls.key"
  mv -f "${TMP_CRT}" "${CERT_DIR}/tls.crt"
  rm -f "${CERT_DIR}/ca.crt" "${CERT_DIR}/.autogenerated_untrusted"

  echo ""
  echo "Tailscale Let's Encrypt certificate installed to ${CERT_DIR}/tls.crt!"
  echo "The running dashboard will hot-reload the new certificate within ~2 seconds."
  echo ""
  echo "Zero-install browser-trusted URL (works on Mac, iPhone, iPad, Android, Windows):"
  echo "  https://${TS_FQDN}:${PORT}"
  exit 0
fi

# ---------------------------------------------------------------------------
# Mode 2: Local Root CA + 365-Day Apple/Chrome-Compliant Multi-SAN Certificate
# ---------------------------------------------------------------------------
LOCAL_HOSTNAME=""
if command -v scutil >/dev/null 2>&1; then
  LOCAL_HOSTNAME="$(scutil --get LocalHostName 2>/dev/null || true)"
fi

LAN_IP_EN0=""
LAN_IP_EN1=""
if command -v ipconfig >/dev/null 2>&1; then
  LAN_IP_EN0="$(ipconfig getifaddr en0 2>/dev/null || true)"
  LAN_IP_EN1="$(ipconfig getifaddr en1 2>/dev/null || true)"
fi

DISCOVERED_JSON="$(python3 - "${TS_BIN}" "${LOCAL_HOSTNAME}" "${LAN_IP_EN0}" "${LAN_IP_EN1}" "${EXTRA_SANS[@]+"${EXTRA_SANS[@]}"}" <<'PY'
import ipaddress, json, re, socket, subprocess, sys

DNS_VALID_RE = re.compile(
    r"^(?:\*\.)?[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)

ts_bin = sys.argv[1] if len(sys.argv) > 1 else ""
local_host = sys.argv[2] if len(sys.argv) > 2 else ""
en0_ip = sys.argv[3] if len(sys.argv) > 3 else ""
en1_ip = sys.argv[4] if len(sys.argv) > 4 else ""
extra_sans = sys.argv[5:]

dns_names = []
ips = []
lan_ipv4s = []
ts_fqdn = ""

def add_dns(cand: str) -> None:
    c = (cand or "").strip()
    if c.lower().startswith("dns:"):
        c = c[4:].strip()
    c = c.rstrip(".")
    if c and DNS_VALID_RE.match(c) and c.lower() not in {x.lower() for x in dns_names}:
        dns_names.append(c)

def add_ip(cand: str, is_lan: bool = False) -> None:
    c = (cand or "").strip()
    if c.lower().startswith("ip:"):
        c = c[3:].strip()
    c = c.split("%")[0]
    if not c:
        return
    try:
        ip_obj = ipaddress.ip_address(c)
        if ip_obj.is_link_local:
            return
        norm = str(ip_obj)
        if norm not in ips:
            ips.append(norm)
        if is_lan and ip_obj.version == 4 and not ip_obj.is_loopback and norm not in lan_ipv4s:
            lan_ipv4s.append(norm)
    except ValueError:
        pass

add_dns("localhost")
add_ip("127.0.0.1")
add_ip("::1")

if local_host:
    lh = local_host.strip().rstrip(".")
    add_dns(lh + ".local" if not lh.endswith(".local") else lh)
    add_dns(lh)

try:
    hn = socket.gethostname().strip().rstrip(".")
    add_dns(hn)
    if hn and not hn.endswith(".local"):
        add_dns(hn + ".local")
except Exception:
    pass

for cand_ip in (en0_ip, en1_ip):
    if cand_ip:
        add_ip(cand_ip, is_lan=True)

# Discover remaining LAN IPv4 addresses via ifconfig (macOS/BSD/Linux) or hostname -I
try:
    r_if = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=4)
    for line in r_if.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] == "inet":
            cand = parts[1].replace("addr:", "")
            try:
                ip_o = ipaddress.ip_address(cand)
                # Treat RFC1918 LAN addresses as primary LAN IPs (exclude CGNAT 100.64.0.0/10 Tailscale)
                is_rfc1918 = ip_o.is_private and not (ip_o in ipaddress.ip_network("100.64.0.0/10"))
                add_ip(cand, is_lan=is_rfc1918)
            except ValueError:
                pass
except Exception:
    try:
        r_hi = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=4)
        for tok in r_hi.stdout.split():
            add_ip(tok, is_lan=True)
    except Exception:
        pass

# Tailscale IPs + MagicDNS FQDN
if ts_bin:
    try:
        r_ts = subprocess.run([ts_bin, "status", "--json"], capture_output=True, text=True, timeout=5)
        if r_ts.returncode == 0 and r_ts.stdout.strip():
            d = json.loads(r_ts.stdout)
            self_node = d.get("Self") or {}
            fqdn = str(self_node.get("DNSName") or "").strip().rstrip(".")
            if fqdn:
                ts_fqdn = fqdn
                add_dns(fqdn)
            add_dns(str(self_node.get("HostName") or ""))
            for tip in self_node.get("TailscaleIPs") or []:
                add_ip(str(tip), is_lan=False)
    except Exception:
        pass

for raw_extra in extra_sans:
    for piece in raw_extra.split(","):
        piece = piece.strip()
        if not piece:
            continue
        low = piece.lower()
        if low.startswith("ip:"):
            add_ip(piece)
        elif low.startswith("dns:"):
            add_dns(piece)
        else:
            try:
                ipaddress.ip_address(piece)
                add_ip(piece)
            except ValueError:
                add_dns(piece)

primary_lan = lan_ipv4s[0] if lan_ipv4s else "127.0.0.1"
print(json.dumps({
    "dns": dns_names,
    "ips": ips,
    "primary_lan": primary_lan,
    "ts_fqdn": ts_fqdn,
}))
PY
)"

PRIMARY_LAN="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["primary_lan"])' "${DISCOVERED_JSON}")"
TS_FQDN_FOUND="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["ts_fqdn"])' "${DISCOVERED_JSON}")"
ALL_SANS_ARGS=()
while IFS= read -r san_item; do
  [[ -n "${san_item}" ]] && ALL_SANS_ARGS+=("${san_item}")
done < <(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print("\n".join(d["dns"] + d["ips"]))' "${DISCOVERED_JSON}")

if [[ "${USE_MKCERT}" -eq 1 ]]; then
  if ! command -v mkcert >/dev/null 2>&1; then
    echo "Error: 'mkcert' not found. Install it first (e.g. 'brew install mkcert') or run without --use-mkcert." >&2
    exit 1
  fi
  echo "Installing mkcert local CA and issuing multi-SAN certificate..."
  mkcert -install
  TMP_CRT="${CERT_DIR}/tls.crt.tmp.$$"
  TMP_KEY="${CERT_DIR}/tls.key.tmp.$$"
  trap 'rm -f "${TMP_CRT}" "${TMP_KEY}"' EXIT
  mkcert -cert-file "${TMP_CRT}" -key-file "${TMP_KEY}" "${ALL_SANS_ARGS[@]}"
  chmod 600 "${TMP_KEY}"
  chmod 644 "${TMP_CRT}"
  mv -f "${TMP_KEY}" "${CERT_DIR}/tls.key"
  mv -f "${TMP_CRT}" "${CERT_DIR}/tls.crt"
  rm -f "${CERT_DIR}/.autogenerated_untrusted"

  MKCERT_CAROOT="$(mkcert -CAROOT)"
  if [[ -f "${MKCERT_CAROOT}/rootCA.pem" ]]; then
    cp -f "${MKCERT_CAROOT}/rootCA.pem" "${CERT_DIR}/ca.crt"
    chmod 644 "${CERT_DIR}/ca.crt"
  fi
  echo "mkcert certificate installed to ${CERT_DIR}/tls.crt and Root CA copied to ${CERT_DIR}/ca.crt."
else
  if ! command -v openssl >/dev/null 2>&1; then
    echo "Error: 'openssl' not found on PATH." >&2
    exit 1
  fi

  # Create Local Root CA if absent (reuses existing CA so trusted phones/Macs stay trusted!)
  if [[ ! -f "${CERT_DIR}/ca.key" || ! -f "${CERT_DIR}/ca.crt" ]]; then
    echo "Generating 10-year Local Root CA (${CERT_DIR}/ca.crt)..."
    openssl genrsa -out "${CERT_DIR}/ca.key" 2048 2>/dev/null
    openssl req -x509 -new -nodes -key "${CERT_DIR}/ca.key" -sha256 -days 3650 \
      -subj "/CN=Agent Trace Collector Local CA/O=Agent Trace Collector" \
      -addext "basicConstraints=critical,CA:TRUE" \
      -addext "keyUsage=critical,keyCertSign,cRLSign" \
      -addext "subjectKeyIdentifier=hash" \
      -addext "authorityKeyIdentifier=keyid:always,issuer" \
      -out "${CERT_DIR}/ca.crt" 2>/dev/null
    chmod 600 "${CERT_DIR}/ca.key"
    chmod 644 "${CERT_DIR}/ca.crt"
  else
    echo "Reusing existing Local Root CA (${CERT_DIR}/ca.crt) so previously trusted devices stay trusted."
  fi

  SAN_EXT_LINES="$(python3 -c '
import json, sys
d = json.loads(sys.argv[1])
lines = [f"DNS.{i+1} = {h}" for i, h in enumerate(d["dns"])]
lines += [f"IP.{i+1} = {ip}" for i, ip in enumerate(d["ips"])]
print("\n".join(lines))
' "${DISCOVERED_JSON}")"

  TMP_CONF="${CERT_DIR}/.openssl_trusted_san.cnf.$$"
  TMP_CSR="${CERT_DIR}/tls.csr.$$"
  TMP_CRT="${CERT_DIR}/tls.crt.tmp.$$"
  TMP_KEY="${CERT_DIR}/tls.key.tmp.$$"
  trap 'rm -f "${TMP_CONF}" "${TMP_CSR}" "${TMP_CRT}" "${TMP_KEY}" "${CERT_DIR}/ca.srl"' EXIT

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
${SAN_EXT_LINES}
EOF

  echo "Issuing 365-day Apple/Chrome-compliant Multi-SAN leaf certificate..."
  if [[ -f "${CERT_DIR}/tls.key" ]]; then
    # Reuse existing leaf key so atomic tls.crt swap has zero key/cert mismatch window during hot-reload
    LEAF_KEY_FOR_CSR="${CERT_DIR}/tls.key"
  else
    openssl genrsa -out "${TMP_KEY}" 2048 2>/dev/null
    chmod 600 "${TMP_KEY}"
    mv -f "${TMP_KEY}" "${CERT_DIR}/tls.key"
    LEAF_KEY_FOR_CSR="${CERT_DIR}/tls.key"
  fi

  openssl req -new -key "${LEAF_KEY_FOR_CSR}" -out "${TMP_CSR}" -config "${TMP_CONF}" 2>/dev/null
  openssl x509 -req -in "${TMP_CSR}" \
    -CA "${CERT_DIR}/ca.crt" -CAkey "${CERT_DIR}/ca.key" -CAcreateserial \
    -out "${TMP_CRT}" -days 365 -sha256 \
    -extensions v3_leaf -extfile "${TMP_CONF}" 2>/dev/null

  chmod 600 "${CERT_DIR}/tls.key" "${CERT_DIR}/ca.key"
  chmod 644 "${TMP_CRT}" "${CERT_DIR}/ca.crt"
  mv -f "${TMP_CRT}" "${CERT_DIR}/tls.crt"
  rm -f "${CERT_DIR}/.autogenerated_untrusted"
fi

if [[ "${TRUST_MACOS}" -eq 1 ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo ""
    echo "Adding ${CERT_DIR}/ca.crt to macOS System Keychain as a trusted Root CA (sudo password required)..."
    sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain "${CERT_DIR}/ca.crt"
    echo "macOS System Keychain trust updated! Restart Chrome/Safari if a tab still caches the old cert."
  else
    echo "Note: --trust-macos is only supported on macOS (detected $(uname -s))."
  fi
fi

echo ""
echo "========================================================================"
echo " Trusted SSL Ready (365-day Apple/Chrome 398-day compliant)"
echo "========================================================================"
echo " Certificate : ${CERT_DIR}/tls.crt"
echo " Root CA     : ${CERT_DIR}/ca.crt"
echo " SANs        : ${ALL_SANS_ARGS[*]}"
echo " Hot-Reload  : Active server picks up the new cert automatically (~2s)."
echo ""
echo " Dashboard URLs:"
echo "   https://localhost:${PORT}"
if [[ "${PRIMARY_LAN}" != "127.0.0.1" ]]; then
  echo "   https://${PRIMARY_LAN}:${PORT}"
fi
if [[ -n "${TS_FQDN_FOUND}" ]]; then
  echo "   https://${TS_FQDN_FOUND}:${PORT}"
fi
echo ""
echo " Trust on iPhone / iPad (one-time, ~20 seconds):"
echo "   1. Open Safari on your iPhone and go to:"
echo "      http://${PRIMARY_LAN}:${PORT}/api/tls/ca.mobileconfig"
echo "   2. Tap 'Allow' to download the configuration profile."
echo "   3. Open Settings -> Profile Downloaded -> Install."
echo "   4. Open Settings -> General -> About -> Certificate Trust Settings"
echo "      and toggle ON 'Agent Trace Collector Local CA'."
echo "   5. Open https://${PRIMARY_LAN}:${PORT} in Safari (green lock, no warning!)."
echo ""
echo " Trust on Android (one-time):"
echo "   1. Open Chrome and download:"
echo "      http://${PRIMARY_LAN}:${PORT}/api/tls/ca.crt"
echo "   2. Open Settings -> Security -> Encryption & credentials ->"
echo "      Install a certificate -> CA certificate -> select the downloaded file."
echo "   3. Open https://${PRIMARY_LAN}:${PORT} in Chrome."
if [[ "${TRUST_MACOS}" -eq 0 && "$(uname -s)" == "Darwin" ]]; then
  echo ""
  echo " Trust on this Mac:"
  echo "   ./scripts/setup-trusted-ssl.sh --trust-macos"
fi
echo ""
echo " Want ZERO-INSTALL trust on every device over Tailscale?"
echo "   ./scripts/setup-trusted-ssl.sh --tailscale"
echo "========================================================================"
