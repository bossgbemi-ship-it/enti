"""Plug real clients into the ear and use it the way an AI would."""

import asyncio
import os
import socket
import sys
import threading
import time
import urllib.request

import pytest

KEY = "test-key-that-is-long-enough"


def text(r):
    return r.content[0].text


async def tour(client, song):
    names = {t.name for t in (await client.list_tools()).tools}
    assert {"ways_to_hear", "split", "balance", "check", "listen", "focus", "look", "play", "feel", "hear_direct"} <= names
    assert "listen" in text(await client.call_tool("ways_to_hear", {}))
    assert "104.0 BPM" in text(await client.call_tool("listen", {"song": song}))
    pic = (await client.call_tool("look", {"song": song, "start": 5, "end": 15})).content[0]
    assert pic.type == "image" and len(pic.data) > 10000
    clip = (await client.call_tool("play", {"song": song, "start": 5, "end": 9, "layer": "lows"})).content[0]
    assert clip.type == "audio" and len(clip.data) > 10000
    bad = await client.call_tool("listen", {"song": "../../etc"})
    assert bad.is_error and "10 characters" in text(bad)
    assert "implant" in text(await client.call_tool("hear_direct", {"song": song, "question": "tempo?"}))


def test_stdio(shelf):
    from mcp import Client, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        p = StdioServerParameters(command=sys.executable, args=["-m", "enti.cli", "mcp"],
                                  env={**os.environ, "PYTHONPATH": "src"})
        async with Client(stdio_client(p)) as c:
            await tour(c, shelf["clean"].id)
    asyncio.run(go())


@pytest.fixture(scope="module")
def web(shelf):
    import uvicorn
    from enti.server import web_app
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ["ENTI_HOSTED"] = "1"
    srv = uvicorn.Server(uvicorn.Config(web_app("0.0.0.0", KEY), port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    t.join()
    os.environ.pop("ENTI_HOSTED")


def http(url, data=None, headers=None, method=None):
    req = urllib.request.Request(url, data, headers or {}, method=method)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_web_connector(web, shelf):
    from mcp import Client
    asyncio.run(_web(Client, f"{web}/k/{KEY}/mcp", shelf["clean"].id))


async def _web(Client, url, song):
    async with Client(url) as c:
        await tour(c, song)
        r = await c.call_tool("add_song", {"source": "/etc/passwd"})
        assert r.is_error and "hosted" in text(r)


def test_locked_without_key(web):
    for path in ("/", "/shelf", "/mcp", "/openapi.json", "/k/wrong/shelf", "/k//shelf"):
        assert http(web + path)[0] == 401
    assert http(web + "/health")[0] == 200
    assert http(web + "/shelf", headers={"Authorization": f"Bearer {KEY}"})[0] == 200


def test_web_api(web, shelf):
    base, js = f"{web}/k/{KEY}", {"Content-Type": "application/json"}
    song = shelf["clean"].id
    code, body = http(f"{base}/api/listen", b'{"song":"%s"}' % song.encode(), js)
    assert code == 200 and b"104.0 BPM" in body
    assert http(f"{base}/api/look", b'{"song":"%s"}' % song.encode(), js)[1].startswith(b"\x89PNG")
    assert http(f"{base}/api/listen", b'{"nope":1}', js)[0] == 400
    assert http(f"{base}/api/listen", b"{}", {"Content-Type": "text/plain"})[0] == 415
    assert b"/api/compare" in http(f"{base}/openapi.json")[1]
    assert http(f"{base}/audio/{song}", headers={"Range": "bytes=0-99"})[0] == 206


def test_links_cannot_reach_private_machines():
    from enti import fetch
    from enti.audio import EarError
    for url in ("http://example.com/a.mp3", "https://127.0.0.1/a.mp3", "https://169.254.169.254/latest",
                "https://localhost/a.mp3", "https://[::1]/a.mp3", "https://10.0.0.8/a.mp3", "file:///etc/passwd"):
        with pytest.raises(EarError):
            fetch.download(url, os.devnull)


def test_open_network_needs_key():
    from enti.server import serve
    with pytest.raises(SystemExit):
        serve("0.0.0.0", 1, None)
