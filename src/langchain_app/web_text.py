"""Fetch text from approved public sources without following redirects."""

import ipaddress
import re
import socket
from urllib.parse import parse_qs, urlsplit

import urllib3
from bs4 import BeautifulSoup
from youtube_transcript_api import YouTubeTranscriptApi

SITES = {"docs.python.org", "en.wikipedia.org", "docs.langchain.com", "www.langchain.com"}
YOUTUBE = {"youtube.com", "www.youtube.com", "youtu.be"}
MAX_BYTES = 2_000_000


def load_text(url):
    parsed = urlsplit(url.strip())
    host = parsed.hostname
    if parsed.scheme != "https" or parsed.netloc.lower() not in SITES | YOUTUBE:
        raise ValueError("Choose an approved HTTPS site.")
    if host in YOUTUBE:
        video_id = (
            parsed.path.lstrip("/")
            if host == "youtu.be"
            else parse_qs(parsed.query).get("v", [""])[0]
        )
        if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id):
            raise ValueError("Provide a YouTube watch or share URL.")
        return " ".join(line.text for line in YouTubeTranscriptApi().fetch(video_id))

    addresses = [item[4][0] for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]
    if not addresses or not all(ipaddress.ip_address(a).is_global for a in addresses):
        raise ValueError("Only public sites are supported.")
    # Connect to the checked address, retaining the original TLS name and Host.
    with urllib3.HTTPSConnectionPool(
        addresses[0],
        port=443,
        server_hostname=host,
        assert_hostname=host,
        cert_reqs="CERT_REQUIRED",
    ) as pool:
        path = parsed.path or "/"
        if not path.startswith("/") or path.startswith("//") or "\\" in path:
            raise ValueError("Invalid path.")
        if parsed.query:
            path += "?" + parsed.query
        with pool.urlopen(
            "GET",
            path,
            headers={"Host": host, "Accept-Encoding": "identity"},
            redirect=False,
            retries=False,
            preload_content=False,
            timeout=urllib3.Timeout(connect=5, read=10),
        ) as response:
            if (
                response.status != 200
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise ValueError("Use a direct public HTML page.")
            mime = response.headers.get("Content-Type", "").split(";")[0]
            if mime not in {"text/html", "text/plain"}:
                raise ValueError("Choose HTML or plain text.")
            data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Page exceeds 2 MB.")
    return BeautifulSoup(data, "html.parser").get_text(" ", strip=True)
