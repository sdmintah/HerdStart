"""Read single files out of a large zip on Hugging Face without downloading the whole zip.

Uses HTTP range requests: Python's zipfile only needs seek/read, so a small file-like
wrapper over the URL lets it read the central directory and then just the members we ask for.
"""
import io
import threading
import ssl
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

CTX = ssl.create_default_context(cafile="/etc/ssl/cert.pem")
HF = "https://huggingface.co/datasets/neis-lab/mmcows/resolve/main/"


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 16):
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, context=CTX) as r:
            self.url = r.url            # follow the redirect once to the storage URL
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.block = block
        self.cache = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, start, end, tries=6):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        for i in range(tries):
            try:
                with urllib.request.urlopen(req, context=CTX, timeout=60) as r:
                    return r.read()
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if i == tries - 1:
                    raise
                time.sleep(2 ** i)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n <= self.block:            # small reads (zip headers) go through a block cache
            out = b""
            while len(out) < n:
                bi = (self.pos + len(out)) // self.block
                if bi not in self.cache:
                    if len(self.cache) > 512:      # header blocks only; keep memory small
                        self.cache.clear()
                    s = bi * self.block
                    self.cache[bi] = self._get(s, min(s + self.block, self.size))
                off = (self.pos + len(out)) - bi * self.block
                out += self.cache[bi][off:off + n - len(out)]
        else:
            out = self._get(self.pos, self.pos + n)
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_remote_zip(path):
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(HF + path), buffer_size=1 << 16))


def iter_members(path, names, workers=3, ahead=12):
    """Yield (name, bytes) for the given members in order, fetched by a few threads.

    At most `ahead` members wait in memory. Names missing from the zip are skipped.
    Each thread keeps its own zip handle.
    """
    local = threading.local()

    def get(name):
        if not hasattr(local, "z"):
            local.z = open_remote_zip(path)
            local.names = set(local.z.namelist())
        return name, (local.z.read(name) if name in local.names else None)

    names = list(dict.fromkeys(names))
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(get, n) for n in names[:ahead]]
        nxt = len(futs)
        while futs:
            name, data = futs.pop(0).result()
            if nxt < len(names):
                futs.append(ex.submit(get, names[nxt]))
                nxt += 1
            if data is not None:
                yield name, data
