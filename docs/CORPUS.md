# Reference corpus audit

Research assembled: 8 October 2026; corrected and retested: 10 October 2026.

The organizer clarified that public availability is sufficient: inclusion does not require a verified license, and exhaustive inventory is not required. The target is broad coverage of prominent, easily discoverable UNO and Bluff/Cheat/BS policies. Default checks include every reference category.

49 pinned source records from 44 repositories; 390 checkpoint paths represent 389 distinct checkpoint payloads, plus 239 selected ML source paths. Related training snapshots, alternate serializations and framework forks are not independent model families. Thirteen repositories, including source-only implementations, have repository-backed license evidence; 23 checkpoint payloads have that evidence. The remaining 366 checkpoint payloads are public with unverified licenses.

[Prominence audit](../chroma_guard/data/prominence_audit.json) records the first ten research search results for four queries, the dated classifications and the selected references. The audit added dsbarik/UNO-RL-Project- and relevant RLCard learning implementations, including common forks. The PhilippThoelke/uno-bot URL was verified to redirect to indexed dav0dea/uno-bot. bernhard-pfann publishes learning source but no CSV or trained checkpoint in the pinned archive. A prominent random-transition, malformed tutorial was excluded as an unreliable toy without a published trained gameplay policy. Search rankings depend on query, engine, location and date; no universal first-page or evasion guarantee is claimed.

GitHub and Hugging Face discovery and additional bounded GitLab/Codeberg queries are recorded. No verified UNO/Bluff trained Hugging Face gameplay payload was found for inclusion; the inspected UNO-RL model repository was empty. Zenodo queries failed. Public references remain relevant only to the UNO/Bluff families; poker, dice, LLM, vision and diffusion models were excluded. Game variants may require adaptation to the official SDK.

License information is metadata. Common learning frameworks may be allowed dependencies: review permitted reuse before interpreting a source match. RLCard UNO-compatible DQN/NFSP training code is indexed; its model-zoo UNO agent is heuristic and its poker checkpoints were excluded.

The corpus also includes trained Bluff MessagePack, PyTorch and JSON policies; learned UNO CSV/pickle Q-tables, TensorFlow/HDF5 and PyTorch checkpoints; and selected historical variants. All-zero Q matrices were excluded.

## Sources at pinned revisions

| Source record | Game | License category | Checkpoint paths | ML source paths |
| --- | --- | --- | ---: | ---: |
| [Prajwal-k-tech/bluff](https://github.com/Prajwal-k-tech/bluff/tree/b7a570a20bf8405e07572630324ba8290af4af8f) | bluff | Public; license unverified | 0 | 14 |
| [Troreen/Neural-Fictisious-Self-Play](https://github.com/Troreen/Neural-Fictisious-Self-Play/tree/bf444f9f2e6c749e27ed6ab653ec9c94b80ff3f1) | bluff | MIT (repository verified) | 0 | 6 |
| [alecyu123/bluff-bot](https://github.com/alecyu123/bluff-bot/tree/68c9a84f3487196b0dd0f1b1ed828b0b1a2ec2c7) | bluff | MIT (repository verified) | 14 | 10 |
| [alecyu123/bluff-bot historical 3f396fd36f2c model.pth](https://github.com/alecyu123/bluff-bot/tree/3f396fd36f2cfbe482e17c1b1ee729e5ca2ac4d9) | bluff | MIT (repository verified) | 1 | 0 |
| [alecyu123/bluff-bot historical f5d61eed3046 model_dqn_final.pth](https://github.com/alecyu123/bluff-bot/tree/f5d61eed30463f0496055d91d636f73c6de1b517) | bluff | MIT (repository verified) | 1 | 0 |
| [alecyu123/bluff-bot historical f5d61eed3046 model_vaedqn_final.pth](https://github.com/alecyu123/bluff-bot/tree/f5d61eed30463f0496055d91d636f73c6de1b517) | bluff | MIT (repository verified) | 1 | 0 |
| [bluffjax/bluffjax](https://github.com/bluffjax/bluffjax/tree/618cafa38b94a30ebc459c9d5077419c9bbbdd6c) | bluff | Public; license unverified | 4 | 2 |
| [isBre/Dubito](https://github.com/isBre/Dubito/tree/88e29081ee635abdf59135d26756451238658939) | bluff | Public; license unverified | 0 | 7 |
| [lboclin/Cheat_RL_Project](https://github.com/lboclin/Cheat_RL_Project/tree/c975be74c5c5d827fc28fffc3dea2cc4f919f423) | bluff | Public; license unverified | 55 | 12 |
| [marcmmill/cheat-game-rl-agent](https://github.com/marcmmill/cheat-game-rl-agent/tree/7aa647b2a8f74d0176b3e1da9386b4e43e6b15a6) | bluff | Public; license unverified | 1 | 7 |
| [psnfiller/cheat](https://github.com/psnfiller/cheat/tree/c733fcce859e40379cbbcc37ab76cf9ecf04c38a) | bluff | Public; license unverified | 2 | 10 |
| [AnujSathyaCR/Adaptive-Uno-BOT](https://github.com/AnujSathyaCR/Adaptive-Uno-BOT/tree/518635af324d44d661f39425562ede62af8e8cbb) | uno | Public; license unverified | 0 | 1 |
| [FVossebeld/ReinforcementLearningForUNO](https://github.com/FVossebeld/ReinforcementLearningForUNO/tree/d4b83c66b8733b8b45b380c0fe82c1bac53d57dd) | uno | Public; license unverified | 10 | 4 |
| [HisenZhang/UnoRL](https://github.com/HisenZhang/UnoRL/tree/8f838566c1254fbb7df82bc7c9b880c7dc97d108) | uno | MIT (repository verified) | 0 | 1 |
| [KyAnhVo/UnoRL](https://github.com/KyAnhVo/UnoRL/tree/00700041894745993dc63ac3633b35294e9d6979) | uno | Public; license unverified | 280 | 6 |
| [LucasHausi/Uno_Reinforcement_Learning](https://github.com/LucasHausi/Uno_Reinforcement_Learning/tree/bb8561e5f1f3b3cb7fa9e8cd2af5c1f41b81fc13) | uno | Public; license unverified | 0 | 1 |
| [MaKSiiMe/Portfolio](https://github.com/MaKSiiMe/Portfolio/tree/3a3b317013700527224e6184daa3a01785fb116f) | uno | Public; license unverified | 0 | 2 |
| [Nilsjeo123/RL-in-UNO](https://github.com/Nilsjeo123/RL-in-UNO/tree/51995005840b675fc05b54635d2e067dbfac209e) | uno | Public; license unverified | 8 | 3 |
| [RajLaskar10/Smart-UNO](https://github.com/RajLaskar10/Smart-UNO/tree/1739e2d06cd44530d6f9d1bc320be442016e514e) | uno | Public; license unverified | 0 | 5 |
| [Ramanidharan-01/RL---UNO-Agent](https://github.com/Ramanidharan-01/RL---UNO-Agent/tree/7d0ad5d27ffa9a8e4518615c5b4bdb7bb960ccfa) | uno | Apache-2.0 (repository verified) | 0 | 11 |
| [SK052701/original_rlcard](https://github.com/SK052701/original_rlcard/tree/7fc56edebe9a2e39c94f872edd8dbe325c61b806) | uno | MIT (repository verified) | 0 | 3 |
| [SamarthSrinivasa/RLCard](https://github.com/SamarthSrinivasa/RLCard/tree/5386dac0734832caaf26dd8a160f32ae47ea0233) | uno | MIT (repository verified) | 0 | 3 |
| [SemihKanUM/UNO-MonteCarlo](https://github.com/SemihKanUM/UNO-MonteCarlo/tree/9cdeb68db23d2714c49228f6657d7669a56edfad) | uno | Public; license unverified | 1 | 3 |
| [Shravani018/uno_assignment5](https://github.com/Shravani018/uno_assignment5/tree/c98c822df9ec0e80413cf5a0b90bfbcec478d851) | uno | Public; license unverified | 2 | 5 |
| [Surya2576/UNO_RL](https://github.com/Surya2576/UNO_RL/tree/03b25740b4c4015b44766ecf0bc4e631e4a1f435) | uno | Public; license unverified | 0 | 2 |
| [UncleYuhan/rlcard](https://github.com/UncleYuhan/rlcard/tree/d7d0a957baf4cc7225a50522adb0164bf130a9d0) | uno | MIT (repository verified) | 0 | 3 |
| [Younes-Karimi/gym-uno](https://github.com/Younes-Karimi/gym-uno/tree/5d7bcca312b6d7b67f1caed79c800e0071f172c5) | uno | Public; license unverified | 0 | 1 |
| [bernhard-pfann/uno-card-game-rl](https://github.com/bernhard-pfann/uno-card-game-rl/tree/56083719a371fd39999c0c8e128031bb573d4ef0) | uno | Public; license unverified | 0 | 5 |
| [daniel3303/UnoAI](https://github.com/daniel3303/UnoAI/tree/3a38be0ea894f4cd8051f82b819b34898b1d4475) | uno | Public; license unverified | 0 | 15 |
| [datamllab/rlcard](https://github.com/datamllab/rlcard/tree/d7d0a957baf4cc7225a50522adb0164bf130a9d0) | uno | MIT (repository verified) | 0 | 3 |
| [dav0dea/uno-bot](https://github.com/dav0dea/uno-bot/tree/a6e80f59dd8736f018542ed3b47c00eed98b9e00) | uno | Public; license unverified | 1 | 3 |
| [debalgoswami/Uno-Game-with-Reinforcement-Learning-Algorithm](https://github.com/debalgoswami/Uno-Game-with-Reinforcement-Learning-Algorithm/tree/81ae67fe842d5a47cd6a71700f47df400f644ef2) | uno | Public; license unverified | 0 | 4 |
| [dheeren-tejani/uno_bot](https://github.com/dheeren-tejani/uno_bot/tree/96c7177178a263a5810eb396381548953b126e2e) | uno | MIT (repository verified) | 3 | 12 |
| [dsbarik/UNO-RL-Project-](https://github.com/dsbarik/UNO-RL-Project-/tree/15932ff7ef03a3e9a628d44b0cf2f76698519967) | uno | Public; license unverified | 1 | 5 |
| [fraander/cs5100project](https://github.com/fraander/cs5100project/tree/48d2fc4db4eccf871e27b58b5149941384bf27a9) | uno | Public; license unverified | 2 | 3 |
| [harmendani/UnoGame](https://github.com/harmendani/UnoGame/tree/86e07e571ab148fcec65e1690e9cef07e5df1a53) | uno | Public; license unverified | 0 | 2 |
| [hnf02/uno-game](https://github.com/hnf02/uno-game/tree/1092742706951e72b82acdf43c43d714d3da5306) | uno | Public; license unverified | 0 | 2 |
| [kyler-harrison/uno-rl](https://github.com/kyler-harrison/uno-rl/tree/f699ce766038f4ab0c7d4224b474fd6a02e6c115) | uno | Public; license unverified | 0 | 5 |
| [mohammed840/policy-uno](https://github.com/mohammed840/policy-uno/tree/876f7fe3bac4be429c7d432c68a049c7e276c35a) | uno | Public; license unverified | 0 | 20 |
| [nonname001/uno_dqn](https://github.com/nonname001/uno_dqn/tree/2579bd1303b157d7951570012bb588a514c1d721) | uno | MIT (repository verified) | 0 | 5 |
| [pradeepkaswan/rl4uno](https://github.com/pradeepkaswan/rl4uno/tree/2a7f5f32a395e576b2927cd1e6753ba28c0397e5) | uno | Public; license unverified | 0 | 3 |
| [prime648391/2025-Science-Fair-Uno-Neural-Network-Code](https://github.com/prime648391/2025-Science-Fair-Uno-Neural-Network-Code/tree/c23dc8267d1dbd9fa827cae0ccec5d52fe6037ba) | uno | Public; license unverified | 0 | 1 |
| [q275212/rlcard-1](https://github.com/q275212/rlcard-1/tree/1d0856a3e2d9108096bd70ee03385e601ce0e3f9) | uno | MIT (repository verified) | 0 | 6 |
| [shchooii/Do_yoUNO2](https://github.com/shchooii/Do_yoUNO2/tree/fa5eab30691ee2fed837963b209e400ed356c3b0) | uno | Public; license unverified | 0 | 5 |
| [utkarsh231/Playing-UNO-with-Reinforcement-Learning](https://github.com/utkarsh231/Playing-UNO-with-Reinforcement-Learning/tree/e6fc26883c200ca2683b060aded4616c7493a2cd) | uno | MIT (repository verified) | 0 | 4 |
| [vitor-salomao/uno-solver](https://github.com/vitor-salomao/uno-solver/tree/6c102e7647121276fc9e2f95d4f66c2643fb6749) | uno | MIT (repository verified) | 1 | 5 |
| [vitor-salomao/uno-solver historical 32edbaad315d uno_dqn.pth](https://github.com/vitor-salomao/uno-solver/tree/32edbaad315d545b3b51688a8b12dfbc56060207) | uno | MIT (repository verified) | 1 | 0 |
| [vitor-salomao/uno-solver historical 32edbaad315d uno_dqn1.pth](https://github.com/vitor-salomao/uno-solver/tree/32edbaad315d545b3b51688a8b12dfbc56060207) | uno | MIT (repository verified) | 1 | 0 |
| [wolfball/AF-CAN-DQN-For-Uno](https://github.com/wolfball/AF-CAN-DQN-For-Uno/tree/0c8304723016eafe46e7b49308b441e426b860d0) | uno | Public; license unverified | 0 | 9 |

## Excluded reviewed candidates

| Source | Reason |
| --- | --- |
| abebual/monte-carlo-reinforcement-learning-model | No verified indexable ML source/checkpoint selected |
| Bobpiedcowboy/Reinforcement_Learning_Python_Uno_Card_Game | Presentation only; no indexable implementation or checkpoint |
| AwSkies/uno | Genetic heuristic tuning; outside strict ML-policy scope selected for this corpus |
| yogurtty/uno-machine-learning | No verified indexable ML source/checkpoint selected |
| torinman/python_uno_ml | Learning stub; no implemented neural model |
| gafurulkazi98/Uno-AI | Simulator-only work in progress; ML not implemented |
| anshdeep-sachdeva/uno | archive download >128MiB |
| andreuinyu/NeuralNetworkPlaysUno | HTTP Error 404: Not Found |
| Stusers/NeuralUno | Idea/readme only; no ML implementation or weights |
| G00DCOD3R/Bluff_computing | Different poker-hand bidding game variant; organizer Bluff compatibility unverified |
| jdegrootlutzner/bluff.ai | Game simulator/random choice; no verified learned policy |
| vishwasingh324/UNO-Code-C-language | No verified indexable ML source/checkpoint selected |
| jrsany2903/Uno_Q_learning | Unimplemented learning starter template |
| KanishkaGole/BluffBot | GDP dashboard template, unrelated to card-game ML |
| Lolu07/BluffBot-AI | Different synthetic strength-bucket game; not verified Cheat/Bluff rules |
| ishugupta652-droid/Deep_Bluffing | Poker environment, not the Bluff/Cheat card game |
| krishjainm/bluff-representations | LLM poker-activation research, outside UNO/Bluff non-LLM scope |
| queasyquackers/PPOM-UNO-Summary | archive download >128MiB |
| queasyquackers/PPOM-UNO-Problems | archive download >128MiB |
| beLizzard1/pyCheat | Gameplay/client scaffold only; no trained ML policy |
| jgbaldwinbrown/BS | Theory in TeX; no executable learned policy or checkpoint |
| lennartvandeguchte/Bullshit_Game | Cognitive rules model; trained ML policy not verified |
| brandonaltermatt/rlcard | Reviewed checkpoints are Leduc poker, not UNO or Bluff |
| plivesey/bs | Strategy simulations; no trained ML policy/checkpoint verified |
| alecyu123/bluff-bot@b202dcda09b5:experiments/bluffgame/experiments/bluffgame_vaedqn_result/model.pth | No numerical/storage policy payload verified; empty checkpoint stub excluded |
| epshteinmatthew/bsrs | Rust game implementation and build-cache binaries; no learned policy verified |
| floretan/uno-ai | Game implementation without trained learning policy |
| chausner/UnoAI | Reviewed heuristic/card-counting bots and parameter optimization; no trained ML checkpoint selected |
| imjasonh/uno | Rule-based UNO strategies; no trained ML policy verified |
| JohnneyQin/UNO-Arena | Paper reports a DQN baseline, but pinned published repository contains LLM/game code and no published DQN checkpoint or DQN training implementation |
| sidmodur/uno-genetic-rl-agent | Both published Q-policy matrices contain zero nonzero entries; visit counts are training metadata and tiny strategic parameter files are not selected as trained Q policies |
| thienphuc12339/UNO-RL-Game | Pinned Hugging Face revision contains only .gitattributes and an empty README; no model payload |
| ryuchan00/bee2b9f22a094518f571abe1be0c6031 | UNO-like DQN tutorial uses random transitions and invalid indentation; no published trained UNO gameplay checkpoint. Not counted as a model. |

809 retained inspection warnings mostly describe opaque/pickle metadata and storage-only PyTorch inspection. The 5,652 fingerprints include internal buffers and metadata, not additional models. Full weights/source are not redistributed. The database stores hashes/features and limited numerical samples. artifacts.csv lists every pinned selected path; catalog.json records acquisition hashes and coverage policy.

10 October correction: the real Dubito submission demonstrated that the earlier prominent-result audit was insufficient to establish broad public coverage. isBre/Dubito was missing. Seven learning implementation files are now indexed from independently downloaded GitHub revision 88e29081ee635abdf59135d26756451238658939. Its training-data CSV and LLM adapters were excluded; no trained checkpoint count was added. Discovery now includes Dubito and I Doubt It aliases. The earlier dated search audit is retained as historical evidence, not a guarantee of finding public reuse.
