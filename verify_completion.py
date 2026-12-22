"""Exercise the loopback completion server against freshly trained CLI weights."""
import http.client
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest


class Completion(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ckpt = str(Path(folder.name) / "trained.bin")
        subprocess.run(["build/llmk", "train", "--channels", "32", "--seq", "64",
                        "--batch", "8", "--lr", "0.01", "--steps", "400",
                        "--save", self.ckpt], check=True, timeout=180)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            self.port = reservation.getsockname()[1]
        self.engine = subprocess.Popen(["build/serve", "--port", str(self.port), "--ckpt", self.ckpt])
        self.addCleanup(self.stop)
        for _ in range(100):
            self.assertIsNone(self.engine.poll())
            try:
                self.assertEqual(self.request("GET", "/health"), {"ready": True})
                break
            except ConnectionRefusedError:
                time.sleep(0.05)
        else:
            self.fail("engine did not start")

    def stop(self):
        self.engine.terminate()
        try:
            self.engine.wait(5)
        except subprocess.TimeoutExpired:
            self.engine.kill()
            self.engine.wait(5)
            raise
        with socket.socket() as probe:
            self.assertNotEqual(probe.connect_ex(("127.0.0.1", self.port)), 0)

    def request(self, method, path, data=None, status=200):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, json.dumps(data) if data else None,
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual(response.status, status)
            if status == 200 and data and data.get("stream"):
                self.assertEqual(response.getheader("Content-Type"), "text/event-stream")
                pieces = []
                while True:
                    line = response.readline()
                    self.assertTrue(line.startswith(b"data: "))
                    self.assertEqual(response.readline(), b"\n")
                    if line == b"data: [DONE]\n":
                        break
                    pieces.append(json.loads(line[6:]))
                self.assertEqual(response.read(), b"")
                return pieces
            self.assertEqual(response.getheader("Content-Type"), "application/json")
            return json.loads(response.read())
        finally:
            conn.close()

    def test_live_checkpoint(self):
        path = "/v1/completions"
        valid = {"model": "llmk", "prompt": "To be", "max_tokens": 32}
        for override in ({"prompt": ""}, {"prompt": "x" * 65}, {"stream": "true"},
                         {"max_tokens": 0}, {"max_tokens": 257}, {"temperature": 3}):
            with self.subTest(override=override):
                self.assertIn("error", self.request("POST", path, valid | override, 400))
        self.assertIn("error", self.request("POST", path, valid | {"model": "absent"}, 404))
        outputs = set()
        for prompt in ("To be", "Whether", "Hamlet"):
            data = valid | {"prompt": prompt, "temperature": 0}
            sample = subprocess.check_output(["build/llmk", "sample", "--ckpt", self.ckpt,
                                              "--prompt", prompt, "--tokens", "32", "--temp", "0"],
                                             timeout=15)
            expected = sample[len(prompt):-1].decode("utf8", errors="replace")
            outputs.add(expected)
            sync = self.request("POST", path, data)
            self.assertEqual(sync["choices"][0]["text"], expected)
            events = self.request("POST", path, data | {"stream": True})
            self.assertGreater(len(events), 2)
            self.assertEqual("".join(e["choices"][0]["text"] for e in events), expected)
            self.assertEqual(events[-1]["choices"][0]["finish_reason"], "length")
            self.assertEqual(sync["usage"], events[-1]["usage"])
            self.assertEqual(sync["usage"], {"completion_tokens": 32, "prompt_tokens": len(prompt),
                                             "total_tokens": len(prompt) + 32})
        self.assertGreater(len(outputs), 1)


if __name__ == "__main__":
    unittest.main()
