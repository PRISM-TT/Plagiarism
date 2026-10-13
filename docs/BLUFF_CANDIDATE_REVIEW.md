# Bluff candidate review — 12 October 2026

This review checks the five repositories supplied by the organizer against CHROMA Guard's model-weight responsibility. Each default branch was resolved to a full commit, then its hash-verified GitHub archive and public release listing were inspected. No public gameplay project, participant code, model pickle or Keras model loader was executed. Reuse-effort assessments are static estimates; competition compatibility was not demonstrated.

Before this review, none of these five repositories was in the indexed database. The existing exclusions already mentioned jdegrootlutzner/bluff.ai. Version 1.4.1 adds the actual saved neural checkpoint from lfvarela/cheat and records why the other four are outside the current weight corpus.

| Repository | ML evidence and available weights | Minimal-change reuse assessment | Current weight database |
| --- | --- | --- | --- |
| [jdegrootlutzner/bluff.ai](https://github.com/jdegrootlutzner/bluff.ai/tree/eb91753f7b2368cde4f28e2a701aee211cd3fdaf) | README claims an ML aim, but bluff.py contains interactive game/simulation code; no implemented learning policy or saved checkpoint was found. | Game code can be copied. It does not supply an already-trained ML model to drop into weights/. | No; reviewed exclusion. |
| [symonkipkemei/bluff-card-game](https://github.com/symonkipkemei/bluff-card-game/tree/006273fba5a738e4079aef993824d5ebf0dea6c8) | CLI game. main.py and parameters.py choose cards using rules/random.choice; no trainable learned parameters or checkpoint found. parameters.py also contains an apparent random.choice[choices] call error. | Reusable game/random-bot code, with implementation fixes and protocol adaptation needed. Not a pretrained ML model. | No; reviewed exclusion. |
| [atodorov284/ToM_Bluff](https://github.com/atodorov284/ToM_Bluff/tree/18d9e34460330e74be33aec218daf44fac4a6bb4) | Yes: tabular Q-learning plus Theory-of-Mind beliefs. zero_order.py initializes an empty Q-table and applies the Q-learning update. Episode loops train agents. No saved trained Q-table/checkpoint found in the inspected tree or releases. | Learning code can be reused, but useful learned parameters require training/online learning. Its four-rank game and action representation need rule/protocol adaptation. | No trained-weight entry; learning source alone is outside the default responsibility. |
| [lfvarela/cheat](https://github.com/lfvarela/cheat/tree/824d8d9f84412ba0408879bb7ab101e3922c42b8) | Yes: logistic regression and neural-network training. neural_network_model is an actual HDF5/Keras 2.1.2 saved model, despite lacking a filename extension. It contains a 16→16→1 sigmoid network with 289 nonzero policy parameters plus Adam optimizer state. | Published weights can be copied without training. The old Python 2/Keras code, commented neural imports and custom game features need porting, dependency setup and an organizer-SDK adapter; no drop-in runtime claim. | Added one public checkpoint in 1.4.1. |
| [BBischof/mindAgents](https://github.com/BBischof/mindAgents/tree/bb11928fd907887ac41a38670d078f556480d15e) | Hosted GPT/Claude/Gemini LLM agents for **The Mind**, a cooperative ascending-number game. No local trained Bluff weights found. Simulation CSVs contain results, not model weights. | Prompts/API integration can be copied, but it needs hosted services and substantial changes to play Bluff. | No; different game and outside non-LLM Bluff scope. |

## Exact evidence links

- [bluff.ai implementation](https://github.com/jdegrootlutzner/bluff.ai/blob/eb91753f7b2368cde4f28e2a701aee211cd3fdaf/bluff.py).
- [bluff-card-game bot decisions](https://github.com/symonkipkemei/bluff-card-game/blob/006273fba5a738e4079aef993824d5ebf0dea6c8/parameters.py).
- [ToM Q-learning implementation](https://github.com/atodorov284/ToM_Bluff/blob/18d9e34460330e74be33aec218daf44fac4a6bb4/bluff-game/agents/zero_order.py) and [training loop](https://github.com/atodorov284/ToM_Bluff/blob/18d9e34460330e74be33aec218daf44fac4a6bb4/bluff-game/test_first_order.py).
- [Cheat checkpoint](https://github.com/lfvarela/cheat/blob/824d8d9f84412ba0408879bb7ab101e3922c42b8/neural_network_model) and [ML training/model.save code](https://github.com/lfvarela/cheat/blob/824d8d9f84412ba0408879bb7ab101e3922c42b8/test_games.py).
- [mindAgents game description](https://github.com/BBischof/mindAgents/blob/bb11928fd907887ac41a38670d078f556480d15e/README.md) and [hosted OpenAI provider](https://github.com/BBischof/mindAgents/blob/bb11928fd907887ac41a38670d078f556480d15e/src/llm/providers/openai.py).

## Checkpoint validation

The indexed file is 23,656 bytes, SHA-256 `dbfa57ac3bc9bb01f8fdbb4af7d1997b661fffaa86c55fd539fc377a523cd4a9`. It was acquired independently from the pinned public repository, rather than from any participant submission.

| Input | Result | Evidence |
| --- | --- | --- |
| Original extensionless file | review_required | exact_bytes |
| Different HDF5 dataset names, metadata and .bin filename | review_required | same_tensor_values |
| Only four policy arrays exported to NPZ; optimizer state removed | review_required | shared_tensor, from the copied nonconstant kernel |
| Same policy tensor shapes with changed numerical values | no_match_in_index | No match against the current public index |

The comparison calls took about 0.011–0.016 seconds in a warm Python process. Timings exclude interpreter/dependency startup. No model was loaded for inference. 143 functional tests passed in 4.418 seconds, including renamed/extensionless HDF5 and external-link rejection regressions. The current corpus contains 50 source records from 45 repositories, 391 checkpoint paths and 390 distinct root checkpoint payloads. Snapshots are not independent model families.

## Remaining coverage limits

lfvarela/cheat also embeds logistic-regression theta vectors directly in Python source. This addition indexes its saved neural-network checkpoint only. The default weights-only service does not extract numeric literals from arbitrary source files, so copied embedded LR coefficients are not covered by this checkpoint entry. Its neural_network_test file is training data, not trained weights, and was neither unpickled nor indexed.

Repository captures select weights/, models/, checkpoints/ and submission.json-declared model paths. Because the original checkpoint sits at repository root with an unconventional name, a full unmodified repository capture needs that path declared, or the checkpoint supplied directly. Participants placing it in weights/ are covered, including missing/changed extensions. No match does not prove originality, and substantial retraining or unsupported transformations can escape.

Machine-readable revisions, archive hashes, database membership before/after and real-checkpoint results: ../chroma_guard/data/bluff_candidate_review.json. Each of the five inspected repositories had no published releases returned by the release-list API. This audit is limited to the recorded commits and those release listings; external/private weights and other historical branches were not exhaustively searched.
