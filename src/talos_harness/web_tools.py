import ipaddress
import os
import re
import socket
import urllib.parse
from html.parser import HTMLParser

import httpx


class _HTMLToText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data:
            self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        lines = [ln.strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


def _is_unsafe_host(hostname: str) -> bool:
    if not hostname or hostname.lower() in ("localhost", "localhost.localdomain"):
        return True
    try:
        infos = socket.getaddrinfo(hostname, None)
    except OSError:
        return True
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
                or ip.is_unspecified
                or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET)
            ):
                return True
        except ValueError:
            continue
    return False


def web_fetch(url: str, max_chars: int = 12_000, max_bytes: int = 2 * 1024 * 1024) -> str:
    cur_url = url
    parsed = urllib.parse.urlparse(cur_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return f"Error: invalid URL '{url}'."
    if _is_unsafe_host(parsed.hostname):
        return f"Error: blocked private/loopback host '{parsed.hostname}'."

    try:
        with httpx.Client(
            timeout=15.0,
            follow_redirects=False,
            trust_env=False,
            headers={"User-Agent": "talos-harness/1.0"},
        ) as hc:
            ctype = ""
            text = ""
            for _ in range(6):
                with hc.stream("GET", cur_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location")
                        if not loc:
                            return f"Error fetching URL: redirect {resp.status_code} without Location."
                        next_url = urllib.parse.urljoin(cur_url, loc)
                        next_parsed = urllib.parse.urlparse(next_url)
                        if next_parsed.scheme not in ("http", "https") or not next_parsed.hostname:
                            return f"Error: blocked invalid redirect URL '{next_url}'."
                        if _is_unsafe_host(next_parsed.hostname):
                            return f"Error: blocked private/loopback redirect host '{next_parsed.hostname}'."
                        cur_url = next_url
                        continue

                    resp.raise_for_status()
                    ctype = resp.headers.get("content-type", "").lower()
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes():
                        if total + len(chunk) > max_bytes:
                            chunks.append(chunk[: max_bytes - total])
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                    encoding = resp.encoding or "utf-8"
                    text = b"".join(chunks).decode(encoding, errors="replace")
                    break
            else:
                return "Error fetching URL: too many redirects."
    except Exception as e:
        return f"Error fetching URL: {e}"

    if "html" in ctype:
        parser = _HTMLToText()
        parser.feed(text)
        text = parser.text()

    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... (truncated at {max_chars} chars)"
    return text or "(empty response)"


def web_search(query: str, max_results: int = 5) -> str:
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            with httpx.Client(timeout=15.0) as hc:
                r = hc.post(
                    "https://api.tavily.com/search",
                    json={"api_key": tavily_key, "query": query, "max_results": max_results},
                )
                r.raise_for_status()
                results = r.json().get("results", [])
                if results:
                    return "\n\n".join(
                        f"- {item.get('title', '')}\n  {item.get('url', '')}\n  {item.get('content', '')[:300]}"
                        for item in results[:max_results]
                    )
        except Exception as e:
            return f"Error searching Tavily: {e}"

    try:
        with httpx.Client(timeout=15.0, headers={"User-Agent": "Mozilla/5.0"}) as hc:
            r = hc.post("https://html.duckduckgo.com/html/", data={"q": query})
            r.raise_for_status()
            html = r.text
    except Exception as e:
        return f"Error performing web search: {e}"

    matches = re.findall(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        html,
        re.DOTALL,
    )
    if not matches:
        return "No search results found."
    out: list[str] = []
    for href, raw_title in matches[:max_results]:
        clean_title = re.sub(r"<[^>]+>", "", raw_title).strip()
        if "duckduckgo.com/l/" in href:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            if "uddg" in qs and qs["uddg"]:
                href = urllib.parse.unquote(qs["uddg"][0])
        out.append(f"- {clean_title}\n  {href}")
    return "\n".join(out)
