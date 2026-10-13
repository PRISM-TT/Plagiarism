# UNO and Bluff repository reuse catalog

Updated: **12 October 2026**. Scope: **every repository currently indexed**, not every repository on GitHub.

The index contains **46 repositories**, represented by **51 pinned source records**, **392 selected checkpoint paths / 391 distinct checkpoint payloads**, and **239 selected learning-source paths**. Historical revisions are source records, not additional repositories. Many checkpoints are snapshots of the same policy; CSV and pickle may serialize the same model.

Public availability is sufficient for inclusion; a verified license is not required. Categories describe static evidence at pinned revisions. **No repository is verified as a zero-effort, drop-in competition submission.** Shared Docker recipes alone are not plagiarism evidence; model payloads are the default comparison target; source comparison is optional legacy behavior.

## Category summary

| Category | Repositories | Meaning |
| --- | ---: | --- |
| Direct reuse candidates: checkpoints plus Docker recipes | 2 | Checkpoint + Docker recipe |
| Checkpoint reuse: container or SDK adapter needed | 15 | Checkpoint files available; packaging/adaptation needed |
| Source-code reuse: no trained checkpoint indexed | 24 | Learning code without indexed weights |
| Framework reuse: training code and dependencies | 5 | Generic learning framework source |

## 1. Direct reuse candidates: checkpoints plus Docker recipes

Published indexed checkpoint files and a Docker recipe are present in the inspected public archive. These are the closest candidates for copying an existing project into a container. Neither Docker build success nor competition-SDK compatibility has been verified. In particular, dheeren-tejani/uno_bot expects its training/model files mounted at /training; copying its Dockerfile alone does not supply them.

| Repository | Game | Indexed checkpoint paths | Indexed learning-source paths | Example indexed file |
| --- | --- | ---: | ---: | --- |
| [psnfiller/cheat](https://github.com/psnfiller/cheat) | Bluff / Cheat / BS | 2 | 10 | [internal/neural/model.json](https://github.com/psnfiller/cheat/blob/c733fcce859e40379cbbcc37ab76cf9ecf04c38a/internal/neural/model.json) |
| [dheeren-tejani/uno_bot](https://github.com/dheeren-tejani/uno_bot) | UNO | 3 | 12 | [backend/checkpoints/easy.pt](https://github.com/dheeren-tejani/uno_bot/blob/96c7177178a263a5810eb396381548953b126e2e/backend/checkpoints/easy.pt) |

Docker recipe details:

- **dheeren-tejani/uno_bot**: [backend/Dockerfile](https://github.com/dheeren-tejani/uno_bot/blob/96c7177178a263a5810eb396381548953b126e2e/backend/Dockerfile).
- **psnfiller/cheat**: [Dockerfile](https://github.com/psnfiller/cheat/blob/c733fcce859e40379cbbcc37ab76cf9ecf04c38a/Dockerfile), [docker-compose.yml](https://github.com/psnfiller/cheat/blob/c733fcce859e40379cbbcc37ab76cf9ecf04c38a/docker-compose.yml).

## 2. Checkpoint reuse: container or SDK adapter needed

Published trained files are indexed, but no Docker recipe was identified in the inspected archive. Participants can copy the checkpoint bytes without training; they may need dependencies, a loader, a container wrapper and an SDK adapter. Static loader-call evidence is available in the readiness audit and does not establish compatibility.

| Repository | Game | Indexed checkpoint paths | Indexed learning-source paths | Example indexed file |
| --- | --- | ---: | ---: | --- |
| [alecyu123/bluff-bot](https://github.com/alecyu123/bluff-bot) | Bluff / Cheat / BS | 17 | 10 | [simulations/bluffgame/experiments/bluffgame_dqn_result (obs=40)/model.pth](https://github.com/alecyu123/bluff-bot/blob/68c9a84f3487196b0dd0f1b1ed828b0b1a2ec2c7/simulations/bluffgame/experiments/bluffgame_dqn_result%20%28obs%3D40%29/model.pth) |
| [bluffjax/bluffjax](https://github.com/bluffjax/bluffjax) | Bluff / Cheat / BS | 4 | 2 | [bluffjax/examples/bluff/checkpoints/bluff_ppo_nfsp_avg_2026-03-03_21-29-57.msgpack](https://github.com/bluffjax/bluffjax/blob/618cafa38b94a30ebc459c9d5077419c9bbbdd6c/bluffjax/examples/bluff/checkpoints/bluff_ppo_nfsp_avg_2026-03-03_21-29-57.msgpack) |
| [lboclin/Cheat_RL_Project](https://github.com/lboclin/Cheat_RL_Project) | Bluff / Cheat / BS | 55 | 12 | [results/dqn_agent/shaped_reward/run_01/training_checkpoint.pth](https://github.com/lboclin/Cheat_RL_Project/blob/c975be74c5c5d827fc28fffc3dea2cc4f919f423/results/dqn_agent/shaped_reward/run_01/training_checkpoint.pth) |
| [lfvarela/cheat](https://github.com/lfvarela/cheat) | Bluff / Cheat / BS | 1 | 0 | [neural_network_model](https://github.com/lfvarela/cheat/blob/824d8d9f84412ba0408879bb7ab101e3922c42b8/neural_network_model) |
| [marcmmill/cheat-game-rl-agent](https://github.com/marcmmill/cheat-game-rl-agent) | Bluff / Cheat / BS | 1 | 7 | [trained_agent.pkl](https://github.com/marcmmill/cheat-game-rl-agent/blob/7aa647b2a8f74d0176b3e1da9386b4e43e6b15a6/trained_agent.pkl) |
| [CaffineDuck67/uno-ai-research](https://github.com/CaffineDuck67/uno-ai-research) | UNO | 1 | 0 | [results/learned_weights.json](https://github.com/CaffineDuck67/uno-ai-research/blob/a27b92013214e8864f76ba6a460392cfdf9db03a/results/learned_weights.json) |
| [dav0dea/uno-bot](https://github.com/dav0dea/uno-bot) | UNO | 1 | 3 | [example_model.h5](https://github.com/dav0dea/uno-bot/blob/a6e80f59dd8736f018542ed3b47c00eed98b9e00/example_model.h5) |
| [dsbarik/UNO-RL-Project-](https://github.com/dsbarik/UNO-RL-Project-) | UNO | 1 | 5 | [uno_agent.pth](https://github.com/dsbarik/UNO-RL-Project-/blob/15932ff7ef03a3e9a628d44b0cf2f76698519967/uno_agent.pth) |
| [fraander/cs5100project](https://github.com/fraander/cs5100project) | UNO | 2 | 3 | [pickle_final.csv](https://github.com/fraander/cs5100project/blob/48d2fc4db4eccf871e27b58b5149941384bf27a9/pickle_final.csv) |
| [FVossebeld/ReinforcementLearningForUNO](https://github.com/FVossebeld/ReinforcementLearningForUNO) | UNO | 10 | 4 | [Agents/Agent_A.h5](https://github.com/FVossebeld/ReinforcementLearningForUNO/blob/d4b83c66b8733b8b45b380c0fe82c1bac53d57dd/Agents/Agent_A.h5) |
| [KyAnhVo/UnoRL](https://github.com/KyAnhVo/UnoRL) | UNO | 280 | 6 | [model_history/mccard_100000](https://github.com/KyAnhVo/UnoRL/blob/00700041894745993dc63ac3633b35294e9d6979/model_history/mccard_100000) |
| [Nilsjeo123/RL-in-UNO](https://github.com/Nilsjeo123/RL-in-UNO) | UNO | 8 | 3 | [trained_models/uno_dmc_cuda_result/0_151574400.pth](https://github.com/Nilsjeo123/RL-in-UNO/blob/51995005840b675fc05b54635d2e067dbfac209e/trained_models/uno_dmc_cuda_result/0_151574400.pth) |
| [SemihKanUM/UNO-MonteCarlo](https://github.com/SemihKanUM/UNO-MonteCarlo) | UNO | 1 | 3 | [my_model200epochscheck.h5](https://github.com/SemihKanUM/UNO-MonteCarlo/blob/9cdeb68db23d2714c49228f6657d7669a56edfad/my_model200epochscheck.h5) |
| [Shravani018/uno_assignment5](https://github.com/Shravani018/uno_assignment5) | UNO | 2 | 5 | [data/models/rl_agent.pt](https://github.com/Shravani018/uno_assignment5/blob/c98c822df9ec0e80413cf5a0b90bfbcec478d851/data/models/rl_agent.pt) |
| [vitor-salomao/uno-solver](https://github.com/vitor-salomao/uno-solver) | UNO | 3 | 5 | [dqn/uno_dqn.pth](https://github.com/vitor-salomao/uno-solver/blob/6c102e7647121276fc9e2f95d4f66c2643fb6749/dqn/uno_dqn.pth) |

## 3. Source-code reuse: no trained checkpoint indexed

Selected public learning implementation code is indexed. No trained checkpoint is indexed for these repositories. Optional legacy --include-code checks can detect copying the code, but these projects should not be counted as ready pretrained models; training or further implementation may be needed.

| Repository | Game | Indexed checkpoint paths | Indexed learning-source paths | Example indexed file |
| --- | --- | ---: | ---: | --- |
| [isBre/Dubito](https://github.com/isBre/Dubito) | Bluff / Cheat / BS | 0 | 7 | [rl/bot.py](https://github.com/isBre/Dubito/blob/88e29081ee635abdf59135d26756451238658939/rl/bot.py) |
| [Prajwal-k-tech/bluff](https://github.com/Prajwal-k-tech/bluff) | Bluff / Cheat / BS | 0 | 14 | [bots/archetype_classifier.py](https://github.com/Prajwal-k-tech/bluff/blob/b7a570a20bf8405e07572630324ba8290af4af8f/bots/archetype_classifier.py) |
| [Troreen/Neural-Fictisious-Self-Play](https://github.com/Troreen/Neural-Fictisious-Self-Play) | Bluff / Cheat / BS | 0 | 6 | [src/simple_nfsp/nfsp_train.py](https://github.com/Troreen/Neural-Fictisious-Self-Play/blob/bf444f9f2e6c749e27ed6ab653ec9c94b80ff3f1/src/simple_nfsp/nfsp_train.py) |
| [AnujSathyaCR/Adaptive-Uno-BOT](https://github.com/AnujSathyaCR/Adaptive-Uno-BOT) | UNO | 0 | 1 | [uno_bot.ipynb](https://github.com/AnujSathyaCR/Adaptive-Uno-BOT/blob/518635af324d44d661f39425562ede62af8e8cbb/uno_bot.ipynb) |
| [bernhard-pfann/uno-card-game-rl](https://github.com/bernhard-pfann/uno-card-game-rl) | UNO | 0 | 5 | [notebooks/analysis.ipynb](https://github.com/bernhard-pfann/uno-card-game-rl/blob/56083719a371fd39999c0c8e128031bb573d4ef0/notebooks/analysis.ipynb) |
| [daniel3303/UnoAI](https://github.com/daniel3303/UnoAI) | UNO | 0 | 15 | [uno_ai/agents/ppo_agent.py](https://github.com/daniel3303/UnoAI/blob/3a38be0ea894f4cd8051f82b819b34898b1d4475/uno_ai/agents/ppo_agent.py) |
| [debalgoswami/Uno-Game-with-Reinforcement-Learning-Algorithm](https://github.com/debalgoswami/Uno-Game-with-Reinforcement-Learning-Algorithm) | UNO | 0 | 4 | [Main.py](https://github.com/debalgoswami/Uno-Game-with-Reinforcement-Learning-Algorithm/blob/81ae67fe842d5a47cd6a71700f47df400f644ef2/Main.py) |
| [harmendani/UnoGame](https://github.com/harmendani/UnoGame) | UNO | 0 | 2 | [learning/MotorLearning.c](https://github.com/harmendani/UnoGame/blob/86e07e571ab148fcec65e1690e9cef07e5df1a53/learning/MotorLearning.c) |
| [HisenZhang/UnoRL](https://github.com/HisenZhang/UnoRL) | UNO | 0 | 1 | [unoplayer.py](https://github.com/HisenZhang/UnoRL/blob/8f838566c1254fbb7df82bc7c9b880c7dc97d108/unoplayer.py) |
| [hnf02/uno-game](https://github.com/hnf02/uno-game) | UNO | 0 | 2 | [main.py](https://github.com/hnf02/uno-game/blob/1092742706951e72b82acdf43c43d714d3da5306/main.py) |
| [kyler-harrison/uno-rl](https://github.com/kyler-harrison/uno-rl) | UNO | 0 | 5 | [src/agent.py](https://github.com/kyler-harrison/uno-rl/blob/f699ce766038f4ab0c7d4224b474fd6a02e6c115/src/agent.py) |
| [LucasHausi/Uno_Reinforcement_Learning](https://github.com/LucasHausi/Uno_Reinforcement_Learning) | UNO | 0 | 1 | [first_steps/demo.ipynb](https://github.com/LucasHausi/Uno_Reinforcement_Learning/blob/bb8561e5f1f3b3cb7fa9e8cd2af5c1f41b81fc13/first_steps/demo.ipynb) |
| [MaKSiiMe/Portfolio](https://github.com/MaKSiiMe/Portfolio) | UNO | 0 | 2 | [Stage4/app/models/agents/ppo_agent.py](https://github.com/MaKSiiMe/Portfolio/blob/3a3b317013700527224e6184daa3a01785fb116f/Stage4/app/models/agents/ppo_agent.py) |
| [mohammed840/policy-uno](https://github.com/mohammed840/policy-uno) | UNO | 0 | 20 | [opponents/__init__.py](https://github.com/mohammed840/policy-uno/blob/876f7fe3bac4be429c7d432c68a049c7e276c35a/opponents/__init__.py) |
| [nonname001/uno_dqn](https://github.com/nonname001/uno_dqn) | UNO | 0 | 5 | [DQN_unoplayer.py](https://github.com/nonname001/uno_dqn/blob/2579bd1303b157d7951570012bb588a514c1d721/DQN_unoplayer.py) |
| [pradeepkaswan/rl4uno](https://github.com/pradeepkaswan/rl4uno) | UNO | 0 | 3 | [agent.py](https://github.com/pradeepkaswan/rl4uno/blob/2a7f5f32a395e576b2927cd1e6753ba28c0397e5/agent.py) |
| [prime648391/2025-Science-Fair-Uno-Neural-Network-Code](https://github.com/prime648391/2025-Science-Fair-Uno-Neural-Network-Code) | UNO | 0 | 1 | [main.py](https://github.com/prime648391/2025-Science-Fair-Uno-Neural-Network-Code/blob/c23dc8267d1dbd9fa827cae0ccec5d52fe6037ba/main.py) |
| [RajLaskar10/Smart-UNO](https://github.com/RajLaskar10/Smart-UNO) | UNO | 0 | 5 | [notebooks/analysis.ipynb](https://github.com/RajLaskar10/Smart-UNO/blob/1739e2d06cd44530d6f9d1bc320be442016e514e/notebooks/analysis.ipynb) |
| [Ramanidharan-01/RL---UNO-Agent](https://github.com/Ramanidharan-01/RL---UNO-Agent) | UNO | 0 | 11 | [UNO Playing agent.py](https://github.com/Ramanidharan-01/RL---UNO-Agent/blob/7d0ad5d27ffa9a8e4518615c5b4bdb7bb960ccfa/UNO%20Playing%20agent.py) |
| [shchooii/Do_yoUNO2](https://github.com/shchooii/Do_yoUNO2) | UNO | 0 | 5 | [components/agents.py](https://github.com/shchooii/Do_yoUNO2/blob/fa5eab30691ee2fed837963b209e400ed356c3b0/components/agents.py) |
| [Surya2576/UNO_RL](https://github.com/Surya2576/UNO_RL) | UNO | 0 | 2 | [UnoCardGame.py](https://github.com/Surya2576/UNO_RL/blob/03b25740b4c4015b44766ecf0bc4e631e4a1f435/UnoCardGame.py) |
| [utkarsh231/Playing-UNO-with-Reinforcement-Learning](https://github.com/utkarsh231/Playing-UNO-with-Reinforcement-Learning) | UNO | 0 | 4 | [agent.py](https://github.com/utkarsh231/Playing-UNO-with-Reinforcement-Learning/blob/e6fc26883c200ca2683b060aded4616c7493a2cd/agent.py) |
| [wolfball/AF-CAN-DQN-For-Uno](https://github.com/wolfball/AF-CAN-DQN-For-Uno) | UNO | 0 | 9 | [AFDQN.py](https://github.com/wolfball/AF-CAN-DQN-For-Uno/blob/0c8304723016eafe46e7b49308b441e426b860d0/AFDQN.py) |
| [Younes-Karimi/gym-uno](https://github.com/Younes-Karimi/gym-uno) | UNO | 0 | 1 | [unoTest.py](https://github.com/Younes-Karimi/gym-uno/blob/5d7bcca312b6d7b67f1caed79c800e0071f172c5/unoTest.py) |

## 4. Framework reuse: training code and dependencies

General DQN/NFSP implementations usable for UNO are indexed. No pretrained UNO checkpoint is indexed for these framework references. A match may reflect a permitted dependency; check the competition policy before treating it as participant-authored model copying.

| Repository | Game | Indexed checkpoint paths | Indexed learning-source paths | Example indexed file |
| --- | --- | ---: | ---: | --- |
| [datamllab/rlcard](https://github.com/datamllab/rlcard) | UNO | 0 | 3 | [rlcard/agents/dqn_agent.py](https://github.com/datamllab/rlcard/blob/d7d0a957baf4cc7225a50522adb0164bf130a9d0/rlcard/agents/dqn_agent.py) |
| [q275212/rlcard-1](https://github.com/q275212/rlcard-1) | UNO | 0 | 6 | [rlcard/agents/dqn_agent.py](https://github.com/q275212/rlcard-1/blob/1d0856a3e2d9108096bd70ee03385e601ce0e3f9/rlcard/agents/dqn_agent.py) |
| [SamarthSrinivasa/RLCard](https://github.com/SamarthSrinivasa/RLCard) | UNO | 0 | 3 | [rlcard/agents/dqn_agent.py](https://github.com/SamarthSrinivasa/RLCard/blob/5386dac0734832caaf26dd8a160f32ae47ea0233/rlcard/agents/dqn_agent.py) |
| [SK052701/original_rlcard](https://github.com/SK052701/original_rlcard) | UNO | 0 | 3 | [rlcard/agents/dqn_agent.py](https://github.com/SK052701/original_rlcard/blob/7fc56edebe9a2e39c94f872edd8dbe325c61b806/rlcard/agents/dqn_agent.py) |
| [UncleYuhan/rlcard](https://github.com/UncleYuhan/rlcard) | UNO | 0 | 3 | [rlcard/agents/dqn_agent.py](https://github.com/UncleYuhan/rlcard/blob/d7d0a957baf4cc7225a50522adb0164bf130a9d0/rlcard/agents/dqn_agent.py) |

## Important confirmed example

**isBre/Dubito** is in the source-code category: seven learning files are indexed, with no trained checkpoint selected. The supplied saved image produced six exact public-source matches, including `rl/bot.py`, `rl/env.py`, `rl/train.py` and `rl/evaluate.py`. Its 47.8 MB dataset is training data, not a trained model. This is historical legacy code evidence. The default weights-only result is inconclusive because no selected model weights are present.

## Pinned revisions

Each repository is listed once below. Multiple revisions reflect the selected historical variants already indexed.

| Repository | Indexed revisions |
| --- | --- |
| [alecyu123/bluff-bot](https://github.com/alecyu123/bluff-bot) | [3f396fd36f2c](https://github.com/alecyu123/bluff-bot/tree/3f396fd36f2cfbe482e17c1b1ee729e5ca2ac4d9), [68c9a84f3487](https://github.com/alecyu123/bluff-bot/tree/68c9a84f3487196b0dd0f1b1ed828b0b1a2ec2c7), [f5d61eed3046](https://github.com/alecyu123/bluff-bot/tree/f5d61eed30463f0496055d91d636f73c6de1b517) |
| [AnujSathyaCR/Adaptive-Uno-BOT](https://github.com/AnujSathyaCR/Adaptive-Uno-BOT) | [518635af324d](https://github.com/AnujSathyaCR/Adaptive-Uno-BOT/tree/518635af324d44d661f39425562ede62af8e8cbb) |
| [bernhard-pfann/uno-card-game-rl](https://github.com/bernhard-pfann/uno-card-game-rl) | [56083719a371](https://github.com/bernhard-pfann/uno-card-game-rl/tree/56083719a371fd39999c0c8e128031bb573d4ef0) |
| [bluffjax/bluffjax](https://github.com/bluffjax/bluffjax) | [618cafa38b94](https://github.com/bluffjax/bluffjax/tree/618cafa38b94a30ebc459c9d5077419c9bbbdd6c) |
| [CaffineDuck67/uno-ai-research](https://github.com/CaffineDuck67/uno-ai-research) | [a27b92013214](https://github.com/CaffineDuck67/uno-ai-research/tree/a27b92013214e8864f76ba6a460392cfdf9db03a) |
| [daniel3303/UnoAI](https://github.com/daniel3303/UnoAI) | [3a38be0ea894](https://github.com/daniel3303/UnoAI/tree/3a38be0ea894f4cd8051f82b819b34898b1d4475) |
| [datamllab/rlcard](https://github.com/datamllab/rlcard) | [d7d0a957baf4](https://github.com/datamllab/rlcard/tree/d7d0a957baf4cc7225a50522adb0164bf130a9d0) |
| [dav0dea/uno-bot](https://github.com/dav0dea/uno-bot) | [a6e80f59dd87](https://github.com/dav0dea/uno-bot/tree/a6e80f59dd8736f018542ed3b47c00eed98b9e00) |
| [debalgoswami/Uno-Game-with-Reinforcement-Learning-Algorithm](https://github.com/debalgoswami/Uno-Game-with-Reinforcement-Learning-Algorithm) | [81ae67fe842d](https://github.com/debalgoswami/Uno-Game-with-Reinforcement-Learning-Algorithm/tree/81ae67fe842d5a47cd6a71700f47df400f644ef2) |
| [dheeren-tejani/uno_bot](https://github.com/dheeren-tejani/uno_bot) | [96c7177178a2](https://github.com/dheeren-tejani/uno_bot/tree/96c7177178a263a5810eb396381548953b126e2e) |
| [dsbarik/UNO-RL-Project-](https://github.com/dsbarik/UNO-RL-Project-) | [15932ff7ef03](https://github.com/dsbarik/UNO-RL-Project-/tree/15932ff7ef03a3e9a628d44b0cf2f76698519967) |
| [fraander/cs5100project](https://github.com/fraander/cs5100project) | [48d2fc4db4ec](https://github.com/fraander/cs5100project/tree/48d2fc4db4eccf871e27b58b5149941384bf27a9) |
| [FVossebeld/ReinforcementLearningForUNO](https://github.com/FVossebeld/ReinforcementLearningForUNO) | [d4b83c66b873](https://github.com/FVossebeld/ReinforcementLearningForUNO/tree/d4b83c66b8733b8b45b380c0fe82c1bac53d57dd) |
| [harmendani/UnoGame](https://github.com/harmendani/UnoGame) | [86e07e571ab1](https://github.com/harmendani/UnoGame/tree/86e07e571ab148fcec65e1690e9cef07e5df1a53) |
| [HisenZhang/UnoRL](https://github.com/HisenZhang/UnoRL) | [8f838566c125](https://github.com/HisenZhang/UnoRL/tree/8f838566c1254fbb7df82bc7c9b880c7dc97d108) |
| [hnf02/uno-game](https://github.com/hnf02/uno-game) | [109274270695](https://github.com/hnf02/uno-game/tree/1092742706951e72b82acdf43c43d714d3da5306) |
| [isBre/Dubito](https://github.com/isBre/Dubito) | [88e29081ee63](https://github.com/isBre/Dubito/tree/88e29081ee635abdf59135d26756451238658939) |
| [KyAnhVo/UnoRL](https://github.com/KyAnhVo/UnoRL) | [007000418947](https://github.com/KyAnhVo/UnoRL/tree/00700041894745993dc63ac3633b35294e9d6979) |
| [kyler-harrison/uno-rl](https://github.com/kyler-harrison/uno-rl) | [f699ce766038](https://github.com/kyler-harrison/uno-rl/tree/f699ce766038f4ab0c7d4224b474fd6a02e6c115) |
| [lboclin/Cheat_RL_Project](https://github.com/lboclin/Cheat_RL_Project) | [c975be74c5c5](https://github.com/lboclin/Cheat_RL_Project/tree/c975be74c5c5d827fc28fffc3dea2cc4f919f423) |
| [lfvarela/cheat](https://github.com/lfvarela/cheat) | [824d8d9f8441](https://github.com/lfvarela/cheat/tree/824d8d9f84412ba0408879bb7ab101e3922c42b8) |
| [LucasHausi/Uno_Reinforcement_Learning](https://github.com/LucasHausi/Uno_Reinforcement_Learning) | [bb8561e5f1f3](https://github.com/LucasHausi/Uno_Reinforcement_Learning/tree/bb8561e5f1f3b3cb7fa9e8cd2af5c1f41b81fc13) |
| [MaKSiiMe/Portfolio](https://github.com/MaKSiiMe/Portfolio) | [3a3b31701370](https://github.com/MaKSiiMe/Portfolio/tree/3a3b317013700527224e6184daa3a01785fb116f) |
| [marcmmill/cheat-game-rl-agent](https://github.com/marcmmill/cheat-game-rl-agent) | [7aa647b2a8f7](https://github.com/marcmmill/cheat-game-rl-agent/tree/7aa647b2a8f74d0176b3e1da9386b4e43e6b15a6) |
| [mohammed840/policy-uno](https://github.com/mohammed840/policy-uno) | [876f7fe3bac4](https://github.com/mohammed840/policy-uno/tree/876f7fe3bac4be429c7d432c68a049c7e276c35a) |
| [Nilsjeo123/RL-in-UNO](https://github.com/Nilsjeo123/RL-in-UNO) | [51995005840b](https://github.com/Nilsjeo123/RL-in-UNO/tree/51995005840b675fc05b54635d2e067dbfac209e) |
| [nonname001/uno_dqn](https://github.com/nonname001/uno_dqn) | [2579bd1303b1](https://github.com/nonname001/uno_dqn/tree/2579bd1303b157d7951570012bb588a514c1d721) |
| [pradeepkaswan/rl4uno](https://github.com/pradeepkaswan/rl4uno) | [2a7f5f32a395](https://github.com/pradeepkaswan/rl4uno/tree/2a7f5f32a395e576b2927cd1e6753ba28c0397e5) |
| [Prajwal-k-tech/bluff](https://github.com/Prajwal-k-tech/bluff) | [b7a570a20bf8](https://github.com/Prajwal-k-tech/bluff/tree/b7a570a20bf8405e07572630324ba8290af4af8f) |
| [prime648391/2025-Science-Fair-Uno-Neural-Network-Code](https://github.com/prime648391/2025-Science-Fair-Uno-Neural-Network-Code) | [c23dc8267d1d](https://github.com/prime648391/2025-Science-Fair-Uno-Neural-Network-Code/tree/c23dc8267d1dbd9fa827cae0ccec5d52fe6037ba) |
| [psnfiller/cheat](https://github.com/psnfiller/cheat) | [c733fcce859e](https://github.com/psnfiller/cheat/tree/c733fcce859e40379cbbcc37ab76cf9ecf04c38a) |
| [q275212/rlcard-1](https://github.com/q275212/rlcard-1) | [1d0856a3e2d9](https://github.com/q275212/rlcard-1/tree/1d0856a3e2d9108096bd70ee03385e601ce0e3f9) |
| [RajLaskar10/Smart-UNO](https://github.com/RajLaskar10/Smart-UNO) | [1739e2d06cd4](https://github.com/RajLaskar10/Smart-UNO/tree/1739e2d06cd44530d6f9d1bc320be442016e514e) |
| [Ramanidharan-01/RL---UNO-Agent](https://github.com/Ramanidharan-01/RL---UNO-Agent) | [7d0ad5d27ffa](https://github.com/Ramanidharan-01/RL---UNO-Agent/tree/7d0ad5d27ffa9a8e4518615c5b4bdb7bb960ccfa) |
| [SamarthSrinivasa/RLCard](https://github.com/SamarthSrinivasa/RLCard) | [5386dac07348](https://github.com/SamarthSrinivasa/RLCard/tree/5386dac0734832caaf26dd8a160f32ae47ea0233) |
| [SemihKanUM/UNO-MonteCarlo](https://github.com/SemihKanUM/UNO-MonteCarlo) | [9cdeb68db23d](https://github.com/SemihKanUM/UNO-MonteCarlo/tree/9cdeb68db23d2714c49228f6657d7669a56edfad) |
| [shchooii/Do_yoUNO2](https://github.com/shchooii/Do_yoUNO2) | [fa5eab30691e](https://github.com/shchooii/Do_yoUNO2/tree/fa5eab30691ee2fed837963b209e400ed356c3b0) |
| [Shravani018/uno_assignment5](https://github.com/Shravani018/uno_assignment5) | [c98c822df9ec](https://github.com/Shravani018/uno_assignment5/tree/c98c822df9ec0e80413cf5a0b90bfbcec478d851) |
| [SK052701/original_rlcard](https://github.com/SK052701/original_rlcard) | [7fc56edebe9a](https://github.com/SK052701/original_rlcard/tree/7fc56edebe9a2e39c94f872edd8dbe325c61b806) |
| [Surya2576/UNO_RL](https://github.com/Surya2576/UNO_RL) | [03b25740b4c4](https://github.com/Surya2576/UNO_RL/tree/03b25740b4c4015b44766ecf0bc4e631e4a1f435) |
| [Troreen/Neural-Fictisious-Self-Play](https://github.com/Troreen/Neural-Fictisious-Self-Play) | [bf444f9f2e6c](https://github.com/Troreen/Neural-Fictisious-Self-Play/tree/bf444f9f2e6c749e27ed6ab653ec9c94b80ff3f1) |
| [UncleYuhan/rlcard](https://github.com/UncleYuhan/rlcard) | [d7d0a957baf4](https://github.com/UncleYuhan/rlcard/tree/d7d0a957baf4cc7225a50522adb0164bf130a9d0) |
| [utkarsh231/Playing-UNO-with-Reinforcement-Learning](https://github.com/utkarsh231/Playing-UNO-with-Reinforcement-Learning) | [e6fc26883c20](https://github.com/utkarsh231/Playing-UNO-with-Reinforcement-Learning/tree/e6fc26883c200ca2683b060aded4616c7493a2cd) |
| [vitor-salomao/uno-solver](https://github.com/vitor-salomao/uno-solver) | [32edbaad315d](https://github.com/vitor-salomao/uno-solver/tree/32edbaad315d545b3b51688a8b12dfbc56060207), [6c102e764712](https://github.com/vitor-salomao/uno-solver/tree/6c102e7647121276fc9e2f95d4f66c2643fb6749) |
| [wolfball/AF-CAN-DQN-For-Uno](https://github.com/wolfball/AF-CAN-DQN-For-Uno) | [0c8304723016](https://github.com/wolfball/AF-CAN-DQN-For-Uno/tree/0c8304723016eafe46e7b49308b441e426b860d0) |
| [Younes-Karimi/gym-uno](https://github.com/Younes-Karimi/gym-uno) | [5d7bcca312b6](https://github.com/Younes-Karimi/gym-uno/tree/5d7bcca312b6d7b67f1caed79c800e0071f172c5) |

## Full artifact and evidence inventories

- [Every selected file, hash and source revision](chroma_guard/chroma_guard/data/artifacts.csv).
- [Pinned acquisition manifest](chroma_guard/chroma_guard/data/catalog.json).
- [Machine-readable reuse-readiness audit](chroma_guard/chroma_guard/data/reuse_readiness.json).
- [Dubito real-image detection validation](chroma_guard/docs/dubito_validation.json).

The readiness audit checks hash-verified public archives for published indexed weights, loading-code candidates and Docker recipe presence. It is static analysis: public projects were not executed to verify gameplay or build success. License metadata does not decide whether the organizer permits reuse. The database can still miss unindexed public repositories or heavily transformed artifacts.
