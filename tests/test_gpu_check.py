"""gpu_check with its real child processes; only torch and nvidia-smi are replaced (tests/fake_gpu)."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sdrl import gpu_check as G  # noqa: E402

FAKE = str(Path(__file__).resolve().parent / "fake_gpu")


class GpuCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def env(self, kinds, **extra):
        return {"FAKE_GPU": ",".join(f"{i}:{k}" for i, k in enumerate(kinds)), "FAKE_GPU_DIR": self.tmp.name,
                "PYTHONPATH": f"{FAKE}:{ROOT / 'src'}", **extra}

    def check(self, *kinds, **kw):
        with mock.patch.dict(os.environ, self.env(kinds)):
            return G.check([str(i) for i in range(len(kinds))], **{"seconds": 2, "again": 0, **kw})

    def test_each_fault_excludes_only_its_gpu(self):
        r = self.check("ok", "hang", "ecc", "lost", "wrong", "badmemory", "crash", "stubborn")
        self.assertEqual(r["good"], ["0"])
        self.assertEqual(set(r["bad"]), set("1234567"))
        for i, words in {"1": "no answer", "2": "ECC", "3": "No CUDA", "4": "matrix", "5": "memory", "6": "exit code -11", "7": "no answer"}.items():
            self.assertIn(words, r["bad"][i])

    def test_a_good_gpu_is_never_excluded_for_another_reason(self):
        r = self.check("ok", "noimport", "cpu", "full", "oom", "once-ecc", "once-hang", "once-crash", "held", "ctxoom", idle=False)
        self.assertEqual((r["bad"], len(r["good"])), ({}, 10))
        self.assertEqual(set(r["notes"]), {"1", "2", "3", "4", "9"})
        r = self.check("slowimport", import_seconds=0.5)
        self.assertEqual((r["good"], list(r["notes"])), (["0"], ["0"]))

    def test_idle_excludes_a_gpu_another_program_holds(self):
        r = self.check("ok", "held", "full", "oom", "ctxoom", idle=True)
        self.assertEqual((r["good"], set(r["bad"])), (["0"], {"1", "2", "3", "4"}))

    def test_idle_tests_under_load(self):
        self.assertEqual(self.check("weak")["good"], ["0"])
        self.assertIn("large", self.check("weak", idle=True)["bad"]["0"])

    def test_group(self):
        self.assertIsNone(self.check("ok", "ok", group=True)["group"])
        for kind in ("nolink", "badsum", "linkhang"):
            with self.subTest(kind):
                r = self.check("ok", kind, group=True)
                self.assertEqual(r["bad"], {})
                self.assertIn("GPU 1", r["group"])

    def test_group_copy_needs_no_nccl(self):
        self.assertIsNone(self.check("ok", "nolink", group="copy")["group"])
        for how, words in (("wrong", "changes the values"), ("hang", "no answer"), ("oom", None)):
            with self.subTest(how), mock.patch.dict(os.environ, {"FAKE_GPU_COPY": how}):
                reason = self.check("ok", "ok", group="copy")["group"]
                self.assertIn(words, reason) if words else self.assertIsNone(reason)

    def test_a_stop_during_the_check_is_not_swallowed(self):
        class Stop(Exception):
            pass
        with mock.patch.object(G, "check", side_effect=Stop), self.assertRaises(Stop):
            G.node_fault("KeyError", ["0"])

    def test_no_child_is_left_behind(self):
        self.check("hang", "stubborn", "ok")
        time.sleep(0.2)
        left = subprocess.run(["pgrep", "-f", "GPUCHECK_IDLE"], capture_output=True, text=True).stdout.split()
        mine = [p for p in left if self.tmp.name.encode() in self.read(f"/proc/{p}/environ")]
        self.assertEqual(mine, [])

    def test_children_end_when_the_caller_is_killed(self):
        p = subprocess.Popen([sys.executable, "-m", "sdrl.gpu_check", "--ids", "0,1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             env={**os.environ, **self.env(["hang", "stubborn"])})
        children = []
        for _ in range(100):
            time.sleep(0.1)
            children = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()
            if len(children) == 2:
                break
        time.sleep(1)
        p.kill()
        p.wait()
        time.sleep(0.5)
        left = [c for c in children if self.tmp.name.encode() in self.read(f"/proc/{c}/environ")]
        self.assertEqual((len(children), left), (2, []))

    @staticmethod
    def read(path):
        try:
            return Path(path).read_bytes()
        except OSError:
            return b""

    def test_ids_when_nvidia_smi_fails_or_hangs(self):
        smi = Path(self.tmp.name) / "nvidia-smi"
        with mock.patch.dict(os.environ, {"PATH": f"{self.tmp.name}:{os.environ['PATH']}"}):
            for body, want in (("printf '0\\n1\\n'", ["0", "1"]), ("printf '0\\n'; echo 'Unable to determine the device handle'; exit 15", None),
                               ("exec sleep 60", None), ("exit 9", None)):
                smi.write_text(f"#!/bin/sh\n{body}\n")
                smi.chmod(0o755)
                began = time.monotonic()
                got = G.smi_ids(seconds=1)
                self.assertLess(time.monotonic() - began, 5)
                if want is None:     # the driver's device files of this machine
                    n = len(list(Path("/dev").glob("nvidia[0-9]*")))
                    want = [str(k) for k in range(n)] or (["0"] if "exit 15" in body else [])
                self.assertEqual(got, want)

    def test_node_fault(self):
        with mock.patch.dict(os.environ, self.env(["ok", "ecc"])):
            kw = {"seconds": 2, "again": 0}
            self.assertIsNone(G.node_fault("KeyError: 'x'", ["0"], **kw))
            self.assertIsNone(G.node_fault("CUDA error: device-side assert triggered", ["0"], **kw))
            self.assertIsNone(G.node_fault("torch.OutOfMemoryError: CUDA out of memory", ["0"], **kw))
            self.assertIn("GPU 1", G.node_fault("KeyError: 'x'", ["0", "1"], **kw))
            self.assertIn("ECC", G.node_fault("RuntimeError: CUDA error: uncorrectable ECC error encountered", ["0"], **kw))
            self.assertIsNone(G.node_fault("KeyError", [], **kw))

    def test_a_check_that_cannot_run_does_not_end_the_worker(self):
        with mock.patch.object(G, "check", side_effect=OSError("no space left on device")):
            self.assertIsNone(G.node_fault("KeyError", ["0"]))
            self.assertIn("ECC", G.node_fault("uncorrectable ECC error", ["0"]))

    def test_counted(self):
        fault = lambda host: {"worker": f"{host}:gpu0:pid1", "node_fault": "GPU 0: hang"}
        plain = {"worker": "a:gpu0:pid1"}
        self.assertEqual(G.counted([fault("a"), fault("a"), fault("a"), fault("b"), plain]), [plain])
        self.assertEqual(len(G.counted([fault("a"), fault("b"), fault("c")])), 3)

    def test_command_line(self):
        def run(kinds, *args):
            p = subprocess.run([sys.executable, "-m", "sdrl.gpu_check", "--ids", ",".join(map(str, range(len(kinds)))), *args],
                               env={**os.environ, **self.env(kinds, GPU_CHECK_AGAIN="0")}, capture_output=True, text=True, timeout=60)
            return p.returncode, p.stdout.strip(), p.stderr
        self.assertEqual(run(["ok", "ok"])[:2], (0, "0,1"))
        code, ids, err = run(["ok", "ecc"])
        self.assertEqual((code, ids), (3, "0"))
        self.assertIn("BROKEN GPU 1", err)
        self.assertEqual(run(["ecc"])[:2], (4, ""))
        code, ids, err = run(["ok", "nolink"], "--group")
        self.assertEqual((code, ids), (4, ""))
        self.assertIn("BROKEN NODE", err)


if __name__ == "__main__":
    unittest.main()
