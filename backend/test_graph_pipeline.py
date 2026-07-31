from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from backend.agents.state import (
    merge_completed_stages,
    merge_stage_durations,
    stage_completion,
)
from backend.graph_pipeline import (
    CheckpointedPipeline,
    build_compliance_graph,
)


class GraphCheckpointTest(unittest.TestCase):
    def test_state_reducers_merge_progress_without_duplicates(self) -> None:
        self.assertEqual(
            {"parse": 1.2, "dispatch": 0.8},
            merge_stage_durations(
                {"parse": 1.0},
                {"parse": 1.2, "dispatch": 0.8},
            ),
        )
        self.assertEqual(
            ["parse", "dispatch"],
            merge_completed_stages(
                ["parse"],
                ["parse", "dispatch"],
            ),
        )
        self.assertEqual(
            {
                "stage_durations": {"risk_agent": 1.235},
                "completed_stages": ["risk_agent"],
            },
            stage_completion("risk_agent", 1.23456),
        )

    def test_failed_node_resumes_without_repeating_completed_nodes(self) -> None:
        attempts = {"parse": 0, "dispatch": 0}

        def completed(state, name, **values):
            return {
                **values,
                "completed_stages": [
                    *(state.get("completed_stages") or []),
                    name,
                ],
            }

        def parse(state):
            attempts["parse"] += 1
            return completed(state, "parse", regions=[])

        def dispatch(state):
            attempts["dispatch"] += 1
            if attempts["dispatch"] == 1:
                raise RuntimeError("simulated failure")
            return completed(state, "dispatch", clauses=[])

        overrides = {
            "parse": parse,
            "dispatch": dispatch,
            "decompose": lambda state: completed(
                state, "decompose", review_points=[]
            ),
            "retrieve": lambda state: completed(
                state, "retrieve", retrieval_results=[]
            ),
            "risk": lambda state: completed(
                state,
                "risk",
                risk_results=[
                    {
                        "status": "NO_RISK",
                        "reasoning_basis": "DIRECT",
                    }
                ],
            ),
            "review": lambda state: self.fail(
                "DIRECT result should skip reviewer"
            ),
            "finalize": lambda state: completed(
                state,
                "finalize",
                report={"output_file": "result.json"},
            ),
        }

        with tempfile.TemporaryDirectory() as tmp:
            connection = sqlite3.connect(
                Path(tmp) / "checkpoint.sqlite3",
                check_same_thread=False,
            )
            graph = build_compliance_graph(
                SqliteSaver(connection),
                node_overrides=overrides,
            )
            config = {"configurable": {"thread_id": "resume-test"}}

            with self.assertRaisesRegex(RuntimeError, "simulated"):
                graph.invoke({"completed_stages": []}, config)

            failed = graph.get_state(config)
            self.assertEqual(("dispatch",), failed.next)
            self.assertEqual(["parse"], failed.values["completed_stages"])

            result = graph.invoke(None, config)
            self.assertEqual(1, attempts["parse"])
            self.assertEqual(2, attempts["dispatch"])
            self.assertEqual("result.json", result["report"]["output_file"])
            self.assertEqual((), graph.get_state(config).next)
            connection.close()

    def test_running_job_is_marked_interrupted_after_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_dir = root / "jobs"
            jobs_dir.mkdir()
            job_id = "a" * 32
            (jobs_dir / f"{job_id}.json").write_text(
                json.dumps(
                    {
                        "job_id": job_id,
                        "status": "RUNNING",
                        "created_at": "2026-01-01T00:00:00+08:00",
                    }
                ),
                encoding="utf-8",
            )

            pipeline = CheckpointedPipeline(
                checkpoint_db=root / "checkpoint.sqlite3",
                jobs_dir=jobs_dir,
                graph=object(),
            )
            restored = pipeline.snapshot(job_id)

            self.assertEqual("INTERRUPTED", restored["status"])
            self.assertTrue(restored["resumable"])
            pipeline.connection.close()


if __name__ == "__main__":
    unittest.main()
