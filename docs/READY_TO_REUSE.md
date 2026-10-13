# Public projects suitable for low-effort reuse

The organizer’s priority is already-made public agents and trained ML files that can be copied into a Docker submission. This list separates published checkpoint projects from learning-source-only projects. License verification is optional.

The current index has 17 repositories with published indexed checkpoint files, out of 46 total reference repositories. Its 391 distinct checkpoint payloads include related training snapshots. 2 inspected repositories combine indexed checkpoints with an existing Docker recipe; most would need a container wrapper. Static evidence does not establish that any is immediately compatible with the organizer’s SDK.

## Published checkpoint projects

| Repository | Game | Selected checkpoint paths | Loading-source evidence | Existing Docker recipe |
| --- | --- | ---: | --- | --- |
| [CaffineDuck67/uno-ai-research](https://github.com/CaffineDuck67/uno-ai-research) | uno | 1 | uno/agents/learned.py | None in inspected archive |
| [FVossebeld/ReinforcementLearningForUNO](https://github.com/FVossebeld/ReinforcementLearningForUNO) | uno | 10 | agent.py, play.py, tournament.py | None in inspected archive |
| [KyAnhVo/UnoRL](https://github.com/KyAnhVo/UnoRL) | uno | 280 | agents/deepq.py, presentation_agents.py, test_agents.py | None in inspected archive |
| [Nilsjeo123/RL-in-UNO](https://github.com/Nilsjeo123/RL-in-UNO) | uno | 8 | evaluate.py | None in inspected archive |
| [SemihKanUM/UNO-MonteCarlo](https://github.com/SemihKanUM/UNO-MonteCarlo) | uno | 1 | model.py | None in inspected archive |
| [Shravani018/uno_assignment5](https://github.com/Shravani018/uno_assignment5) | uno | 2 | agents/rl_agent.py, experiments/mcts_grid_search.py, experiments/plot_grid_results.py | None in inspected archive |
| [alecyu123/bluff-bot](https://github.com/alecyu123/bluff-bot) | bluff | 17 | mod-RLCard/rlcard/agents/cfr_agent.py, mod-RLCard/rlcard/agents/dmc_agent/model.py, mod-RLCard/rlcard/agents/dmc_agent/trainer.py | None in inspected archive |
| [bluffjax/bluffjax](https://github.com/bluffjax/bluffjax) | bluff | 4 | bluffjax/examples/HUL/hul_ppo_nfsp.py, bluffjax/examples/HUL/hul_pqn_nfsp.py, bluffjax/examples/HUL/hul_rebel.py | None in inspected archive |
| [dav0dea/uno-bot](https://github.com/dav0dea/uno-bot) | uno | 1 | agent.py, play.py | None in inspected archive |
| [dheeren-tejani/uno_bot](https://github.com/dheeren-tejani/uno_bot) | uno | 3 | backend/app/rlbot.py, metadata/evaluate.py, metadata/league.py | backend/Dockerfile |
| [dsbarik/UNO-RL-Project-](https://github.com/dsbarik/UNO-RL-Project-) | uno | 1 | app.py, train.py | None in inspected archive |
| [fraander/cs5100project](https://github.com/fraander/cs5100project) | uno | 2 | QPlayer.py, test_qtable.py, time_reinforcement.py | None in inspected archive |
| [lboclin/Cheat_RL_Project](https://github.com/lboclin/Cheat_RL_Project) | bluff | 55 | agents_dqn/rl_agent.py, dqn_cheat.py, evaluate_all_models.py | None in inspected archive |
| [lfvarela/cheat](https://github.com/lfvarela/cheat) | bluff | 1 | Not verified | None in inspected archive |
| [marcmmill/cheat-game-rl-agent](https://github.com/marcmmill/cheat-game-rl-agent) | bluff | 1 | play.py, play_no_strat.py, read_qtable.py | None in inspected archive |
| [psnfiller/cheat](https://github.com/psnfiller/cheat) | bluff | 2 | internal/gamelog/gamelog.go, internal/neural/model.go, internal/nn/model.go | Dockerfile, docker-compose.yml |
| [vitor-salomao/uno-solver](https://github.com/vitor-salomao/uno-solver) | uno | 3 | dqn/model.py, dqn/play.py, dqn/train.py | None in inspected archive |

## Supporting source references

Projects without indexed checkpoints supply optional legacy code-reuse evidence; the default checker compares model weights only. They are not counted as ready trained models. Generic learning frameworks are kept separate and matches require checking permitted dependencies.

## Detection target

Default checks compare trained weight payloads found in the final Docker image. Renaming or changing the Dockerfile does not conceal identical indexed weights; optional --include-code also compares source. A shared Dockerfile or common base image alone does not establish copied ML work. Training data and empty/all-zero policy stubs are not counted as trained model references.

The machine-readable per-source inventory is `chroma_guard/data/reuse_readiness.json`, including selected checkpoint paths, loading-source candidates and Docker recipe paths at pinned revisions. Finding weights plus loading code indicates a practical reuse candidate; gameplay, dependency availability and SDK adaptation have not been validated by executing these projects.
