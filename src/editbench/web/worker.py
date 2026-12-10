"""A single resident inference subprocess for the interactive lab."""

import atexit
import io
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from threading import Lock
from time import perf_counter

from PIL import Image

from ..methods import EditInput, create_method
from ..worker import measure_edit


def send(stream, message, image=None):
    payload = b""
    if image is not None:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=1)
        payload = buffer.getvalue()
    stream.write(json.dumps(dict(message, image_bytes=len(payload))).encode() + b"\n")
    stream.write(payload)
    stream.flush()


def receive(stream):
    header = stream.readline()
    if not header:
        raise EOFError
    message = json.loads(header)
    size = message.pop("image_bytes")
    image = None
    if size:
        encoded = stream.read(size)
        if len(encoded) != size:
            raise EOFError
        with Image.open(io.BytesIO(encoded)) as opened:
            image = opened.copy()
    return message, image


class LabWorker:
    def __init__(self):
        self.process = None
        self.config = None
        self.lock = Lock()
        atexit.register(self.close)

    def close(self):
        with self.lock:
            self._stop()

    def _stop(self):
        process, self.process = self.process, None
        self.config = None
        if process is None:
            return
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        process.stdout.close()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def _start(self, config):
        self._stop()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        src = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
        self.process = subprocess.Popen(
            [config.get("python", sys.executable), "-m", "editbench.web.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        self.config = config
        send(self.process.stdin, {"config": config})

    def edit(self, config, request, params):
        # Built-in sliders control per-edit settings. A plugin constructor may
        # depend on its params, so give custom plugins their full effective config.
        if config.get("plugin"):
            config = dict(config, params=params)
        request_info = {
            "source_prompt": request.source_prompt,
            "target_prompt": request.target_prompt,
            "seed": request.seed,
            "conditions": request.conditions,
            "params": params,
        }
        start = perf_counter()
        with self.lock:
            try:
                if self.process is None or self.process.poll() is not None or self.config != config:
                    self._start(config)
                send(self.process.stdin, request_info, request.image)
                record, image = receive(self.process.stdout)
            except (OSError, EOFError) as error:
                self._stop()
                raise RuntimeError("The inference worker exited before returning a result.") from error
            if "error" in record:
                self._stop()
                raise RuntimeError(record["error"])
        record["server_seconds"] = perf_counter() - start
        return image, record


def run(source, destination):
    try:
        message, _ = receive(source)
    except EOFError:
        return
    config = message["config"]
    editor = torch = cuda = None
    while True:
        try:
            message, image = receive(source)
        except EOFError:
            return
        load_seconds = None
        try:
            if editor is None:
                start = perf_counter()
                editor = create_method(config)
                if config.get("device", "").startswith("cuda"):
                    import torch

                    cuda = torch.device(config["device"])
                    torch.cuda.synchronize(cuda)
                load_seconds = perf_counter() - start
            params = message.pop("params")
            if not config.get("plugin") and config["method"] != "identity":
                editor.params = params
            request = EditInput(image=image, **message)
            result, seconds, memory = measure_edit(editor, request, torch, cuda)
            send(destination, {
                "steps": result.steps,
                "nfe": result.nfe,
                "seconds": seconds,
                "load_seconds": load_seconds,
                "peak_cuda_allocated_bytes": memory,
            }, result.image)
        except Exception as error:
            traceback.print_exc()
            # A failed edit may leave mutable schedulers, hooks or CUDA state dirty.
            send(destination, {"error": f"{type(error).__name__}: {error}"})
            return


if __name__ == "__main__":
    # Libraries and plugins may print during import or inference. Keep those
    # messages in the server log and reserve the original stdout for replies.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as replies:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        run(sys.stdin.buffer, replies)
