"""CPU tests of the Nsight extraction, including overlap and isolation."""

import sqlite3
import unittest

from analyze_decode import analyze, duration, inside, merged


class TimelineTests(unittest.TestCase):
    def test_union_and_clipping(self):
        ranges = [(2, 8), (1, 6), (10, 15), (3, 4), (15, 16), (11, 11)]
        self.assertEqual(merged(ranges), [(1, 8), (10, 16)])
        self.assertAlmostEqual(duration(inside(ranges, 5, 13)), 0.006)

    def test_decode_only_and_versioned_apis(self):
        db = sqlite3.connect(":memory:")
        db.executescript("""
            CREATE TABLE StringIds (id, value);
            INSERT INTO StringIds VALUES (1,'rsi.decode.01'), (2,'cudaGraphLaunch_v10000'),
                (3,'cudaStreamSynchronize_v3020'), (4,'kernel');
            CREATE TABLE NVTX_EVENTS (start, end, globalTid, text, textId);
            INSERT INTO NVTX_EVENTS VALUES (0,900,42,'rsi.prefill',NULL), (1000,4000,42,NULL,1),
                (1000,1200,42,'rsi.prepare',NULL), (1200,2000,42,'rsi.model',NULL),
                (2000,4000,42,'rsi.sample',NULL);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, correlationId, nameId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1300,1500,42,7,2), (2100,3500,42,8,3),
                (1200,2000,43,9,2), (100,200,42,10,2);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, globalPid, correlationId, shortName, graphNodeId);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1450,2300,0,7,4,1), (1800,3000,0,7,4,2),
                (1100,3900,16777216,99,4,3), (100,700,0,10,4,NULL);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start, end, globalPid);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2900,3300,0);
        """)
        result = analyze(db)["mean"]
        self.assertEqual(result["api_calls"], 2)
        self.assertEqual(result["graph_launches"], 1)
        self.assertEqual(result["graph_kernels"], 2)
        self.assertAlmostEqual(result["gpu_union_us"], 1.85)
        self.assertAlmostEqual(result["sync_us"], 1.4)
        self.assertAlmostEqual(result["sync_without_gpu_us"], 0.2)
        self.assertAlmostEqual(result["model_without_gpu_or_api_us"], 0.1)
        db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
