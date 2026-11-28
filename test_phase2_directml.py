import unittest

import numpy as np

import phase2


try:
    import torch_directml
except ImportError:
    HAS_DIRECTML = False
else:
    HAS_DIRECTML = torch_directml.device_count() > 0


@unittest.skipUnless(HAS_DIRECTML, "DirectML GPU is not available")
class DirectMLReplayTests(unittest.TestCase):
    def test_batched_replay_matches_cpu_when_no_injuries_occur(self):
        players = 11
        days = 34
        positions = np.array(
            ["Goalkeeper"] + ["Defender"] * 4 + ["Midfield"] * 3 + ["Attack"] * 3
        )
        history = {
            "ids": np.arange(players),
            "actual": np.zeros((days, players)),
            "external": np.zeros((days, players)),
            "cap": np.full(players, 90.0),
            "pos": positions,
            "age": np.full(players, 25.0),
            "active": np.ones((days, players), dtype=bool),
            "matches": np.array([t in (28, 30, 32) for t in range(days)]),
            "congestion": np.zeros(days),
        }
        no_events = lambda _: np.zeros(players)

        expected = np.vstack([
            np.repeat([phase2.replay(
                history,no_events,np.array([2,3]),policy,np.random.default_rng(415)
            )],3,axis=0)
            for policy in ("no_rest","fixed","adaptive")
        ])
        actual = np.vstack([
            phase2.replay_directml(
                history,np.zeros(9),-100.0,np.array([2,3]),policy,
                [415,0,index],3,2
            )
            for index,policy in enumerate(("no_rest","fixed","adaptive"))
        ])

        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)

    def test_preferred_xi_unavailable_is_counted_once_per_match(self):
        players = 11
        days = 29
        history = {
            "ids": np.arange(players),
            "actual": np.zeros((days, players)),
            "external": np.zeros((days, players)),
            "cap": np.full(players, 90.0),
            "pos": np.array(
                ["Goalkeeper"] + ["Defender"] * 4 + ["Midfield"] * 3 + ["Attack"] * 3
            ),
            "age": np.full(players, 25.0),
            "active": np.ones((days, players), dtype=bool),
            "matches": np.array([t == 28 for t in range(days)]),
            "congestion": np.zeros(days),
        }
        all_events = lambda x: np.ones(x.shape[0])

        expected = phase2.replay(
            history,all_events,np.array([1]),"no_rest",np.random.default_rng(415)
        )
        actual = phase2.replay_directml(
            history,np.zeros(9),100.0,np.array([1]),"no_rest",[415,0,0],2,2
        )[0]

        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual[3], 1)


if __name__ == "__main__":
    unittest.main()
