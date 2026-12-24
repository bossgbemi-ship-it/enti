"""Download a song from a link without letting the link reach private machines."""

import http.client
import ipaddress
import re
import socket
import ssl
from urllib.parse import urljoin, urlsplit

from .audio import EarError

MAX_BYTES = 200 * 1024 * 1024


def _public_ip(host, port):
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise EarError(f"Could not find {host}.")
    ips = [i[4][0] for i in infos]
    if not ips or any(not ipaddress.ip_address(ip.split("%")[0]).is_global for ip in ips):
        raise EarError("That link points at a private address, so it was refused.")
    return ips[0]


class _Pinned(http.client.HTTPSConnection):
    """Connects to the exact IP that was checked, so DNS cannot swap it."""

    def __init__(self, host, port, ip):
        super().__init__(host, port, timeout=30, context=ssl.create_default_context())
        self._ip = ip

    def connect(self):
        sock = socket.create_connection((self._ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _direct(url):
    m = re.search(r"drive\.google\.com/(?:file/d/|open\?id=)([\w-]+)", url)
    if m:
        return f"https://drive.usercontent.google.com/download?id={m[1]}&export=download&confirm=t"
    if "dropbox.com/" in url:
        return re.sub(r"([?&])dl=0", r"\1dl=1", url)
    return url


def download(url, dest):
    url = _direct(url)
    for _ in range(6):
        u = urlsplit(url)
        if u.scheme != "https" or not u.hostname:
            raise EarError("Only https links are accepted.")
        port = u.port or 443
        conn = _Pinned(u.hostname, port, _public_ip(u.hostname, port))
        try:
            conn.request("GET", (u.path or "/") + (f"?{u.query}" if u.query else ""),
                         headers={"User-Agent": "enti-ear"})
            r = conn.getresponse()
            if r.status in (301, 302, 303, 307, 308):
                url = urljoin(url, r.getheader("Location") or "")
                continue
            if r.status != 200:
                raise EarError(f"The link answered with error {r.status}.")
            if "text/html" in (r.getheader("Content-Type") or ""):
                raise EarError("That link opens a web page, not an audio file. "
                               "Use a direct file link, and make sure it is shared.")
            size = 0
            with open(dest, "wb") as f:
                while chunk := r.read(1 << 16):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise EarError("That file is over 200 MB.")
                    f.write(chunk)
            return
        except (OSError, http.client.HTTPException) as e:
            raise EarError(f"The download failed: {e}")
        finally:
            conn.close()
    raise EarError("Too many redirects.")
