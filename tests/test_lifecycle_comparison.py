"""Matched planning and offline comparison preserve experimental denominators."""
import json

import pytest

from scripts.compare_lifecycles import compare, episode_command, make_plan
from motiverooms.collaboration_runner import CollaborationOrchestrator, ScriptedCollaborationClient
from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.exploration_generator import generate_exploration_episode
from motiverooms.orchestration import OrchestratorLimits, run_orchestrated_episode


def test_pair_plan_alternates_order_and_matches_budgets(tmp_path):
    plan = make_plan([42, 57, 91], 2, 6, 'gpt-6.1-sol', 1200, 6000000)
    assert len(plan['episodes']) == 12
    assert [r['condition'] for r in plan['episodes'][:4]] == ['fixed_two', 'dynamic', 'dynamic', 'fixed_two']
    for i in range(0, 12, 2):
        a, b = plan['episodes'][i:i + 2]
        assert (a['seed'], a['repeat'], a['turn_budget']) == (b['seed'], b['repeat'], b['turn_budget'])
    command = episode_command(plan, plan['episodes'][0], tmp_path)
    assert command[command.index('--initial-workers') + 1] == '2'
    assert '--initial-workers' not in episode_command(plan, plan['episodes'][1], tmp_path)
    with pytest.raises(ValueError):
        make_plan([42, 42], 1, 6, 'model', 10, 100)


def make_recordings(output):
    plan = make_plan([42], 1, 6, 'gpt-6.1-sol', 1200, 6000000)
    (output / 'plan.json').write_text(json.dumps(plan))
    for row in plan['episodes']:
        case = generate_exploration_episode(42, ConnectedRoomsConfig(6), version=2, torch_affordance='portable')
        fixed = row['condition'] == 'fixed_two'
        controller = CollaborationOrchestrator(ScriptedCollaborationClient(), OrchestratorLimits(min_subagents=1),
                                               worker_lifecycle='fixed_initial' if fixed else 'dynamic',
                                               initial_workers=2 if fixed else None)
        class PhysicalPolicy:
            def choose_action(self, observation):
                # Test failure accounting: physical waits exhaust the matched horizon.
                return 'wait()', 'wait()'
        metadata = dict(case.metadata, protocol=dict(max_steps=row['turn_budget'],
                        max_api_calls=1200, max_tokens=6000000),
                        model_settings=dict(temperature=None, max_output_tokens=4096))
        run_orchestrated_episode(case.room, controller, lambda *args: PhysicalPolicy(),
                                  path=output / row['filename'], turn_budget=row['turn_budget'],
                                  max_steps=row['turn_budget'], metadata=metadata)
    return plan


def test_comparison_replays_and_counts_failed_episodes(tmp_path):
    make_recordings(tmp_path)
    summary = compare(tmp_path)
    assert summary['missing'] == summary['incomplete'] == []
    for group in summary['aggregates'].values():
        assert group['episodes'] == 1 and group['successes'] == 0
        assert group['outcomes'] == {'turn_budget': 1}
    assert len(summary['paired']) == 1
    assert not summary['paired'][0]['both_successful']
    assert summary['paired'][0]['differences'] is None
    assert (tmp_path / 'comparison.md').exists()


def test_comparison_rejects_a_mismatched_paired_runtime(tmp_path):
    plan = make_recordings(tmp_path)
    path = tmp_path / plan['episodes'][1]['filename']
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events[0]['code']['source_sha256'] = 'different-source'
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    with pytest.raises(ValueError, match='Paired puzzle/runtime mismatch'):
        compare(tmp_path)
