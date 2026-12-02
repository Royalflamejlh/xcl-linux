import importlib.machinery
import importlib.util
import io
import unittest
from pathlib import Path

loader = importlib.machinery.SourceFileLoader("psotrace", str(Path(__file__).with_name("psotrace")))
spec = importlib.util.spec_from_loader("psotrace", loader)
psotrace = importlib.util.module_from_spec(spec)
loader.exec_module(psotrace)

R1, R2, R3 = "00000000000000a1", "00000000000000b2", "00000000000000c3"
LOG = [
    f"[   10.000][  100][INFO ] [SHADER] compute {R1} translated: wave64, split, 4096 B console code, [64, 1, 1] threads a group, 20000 B DXIL, the halves meet at 3 places",
    f"[   10.100][  100][INFO ] [SHADER] pixel {R2} to DXC: 9000 B HLSL, the direct translator refused it: wave64 graphics v_writelane spill needs the HLSL path",
    f"[   10.900][  100][INFO ] [SHADER] pixel {R2} translated: HLSL, 9000 B HLSL, 3000 B DXIL, DXC 800 ms",
    f"[   11.000][  100][INFO ] [SHADER] mesh {R3} to DXC: 50000 B HLSL",
    f"[   11.000][  100][INFO ] [SHADER] vertex {R3} from the translated cache: 1500 B DXIL",
    f"[   12.000][  101][INFO ] D3D12.X: driver compile start #1: compute PSO, 20000 B DXIL, record {R1}, driver blob supplied",
    "[   12.000][  101][INFO ] D3D12.X: driver compile finish #1: compute PSO, 20000 B DXIL, 4 ms",
    f"[   13.000][  101][INFO ] D3D12.X: driver compile start #2: compute retry PSO, 20000 B DXIL, record {R1}, driver blob absent",
    f"[   14.000][  102][INFO ] Shader preparation: worker 3: driver compile start: compute PSO 1111111111111111-4e20-0.pso, 20000 B DXIL, record {R1}, driver blob 64 B supplied",
    f"[   14.500][  102][INFO ] Shader preparation: worker 3: driver compile finish: compute PSO 1111111111111111-4e20-0.pso, 20000 B DXIL, record {R1}, 500 ms, made",
    "[   14.500][  102][INFO ] Shader preparation: worker 3: driver gave back for compute PSO 1111111111111111-4e20-0.pso: a new blob of 70 B",
    "[   14.500][  102][INFO ] Shader preparation: worker 3: driver blob of compute PSO 1111111111111111-4e20-0.pso: written",
    "xcl: Shader preparation: worker 1: D3D12.X: driver compile start #1: graphics PSO, 7000 B DXIL, record 00000000000000d4, driver blob absent; VS 1 ms, PS 2 ms, gate 0 ms",
]


class ReadTests(unittest.TestCase):
    def setUp(self):
        self.r = psotrace.read(LOG)

    def test_forms_and_sizes_are_counted_by_stage(self):
        self.assertEqual(dict(self.r["forms"]), {("compute", "split"): [20000], ("pixel", "HLSL"): [3000]})
        self.assertEqual(self.r["cached"], 1)

    def test_a_dxc_compile_without_its_translation_is_unfinished(self):
        self.assertEqual(list(self.r["dxc"]), [("-", R3)])

    def test_starts_are_matched_to_finishes_by_process(self):
        self.assertEqual(sorted(self.r["open"]), [("-", "#2"), ("w1", "#1")])
        self.assertEqual(sorted(c[0] for c in self.r["compiles"]), [4, 500])

    def test_a_retry_is_a_refused_blob(self):
        self.assertEqual([(w, rec) for w, rec, _, _ in self.r["refused"]], [("-", R1)])

    def test_blobs(self):
        self.assertEqual((self.r["blobs"]["supplied"], self.r["blobs"]["absent"], self.r["written"]), (2, 2, 1))
        self.assertEqual(dict(self.r["gave"]), {"a new blob of N B": 1})

    def test_the_report_names_the_unfinished_record(self):
        out = io.StringIO()
        psotrace.report(self.r, 10, out)
        self.assertIn("unfinished: 2 driver compiles, 1 DXC compiles", out.getvalue())
        self.assertIn("record 00000000000000d4", out.getvalue())

    def test_percentiles_are_nearest_rank(self):
        self.assertEqual([psotrace.pct([1, 2, 3, 4], p) for p in (50, 90, 99)], [2, 4, 4])


if __name__ == "__main__":
    unittest.main()
