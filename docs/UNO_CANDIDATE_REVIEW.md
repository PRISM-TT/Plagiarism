# UNO candidate review — 12 October 2026

The organizer supplied four repositories, with explicit checkpoint links for UnoBot and Deep UNO Arena. This audit resolves each default branch to a full commit, verifies a downloaded public GitHub archive by SHA-256, reads the inference/training implementation without executing it, compares actual database membership, and exercises copied-weight detection. No participant code, public gameplay module, Torch pickle or TensorFlow/Keras model loader was executed. Runtime reuse effort is a static estimate, not a verified SDK adaptation.

| Repository | ML and published weights | Reuse assessment | Database before → after |
| --- | --- | --- | --- |
| [dav0dea/uno-bot](https://github.com/dav0dea/uno-bot/tree/a6e80f59dd8736f018542ed3b47c00eed98b9e00) | Neural Q-learning with Keras Dense layers, replay memory and saved `example_model.h5`. It uses a neural value approximator, rather than just a tabular Q-table. | Weights immediately copyable without training. Existing model loader and playable GUI exist. Legacy TensorFlow/Keras APIs, custom state/action representation and randomly chosen wild-card colours need dependency/rule/SDK adaptation. | Already indexed → unchanged; current checkpoint hash verified. |
| [dsbarik/UNO-RL-Project-](https://github.com/dsbarik/UNO-RL-Project-/tree/15932ff7ef03a3e9a628d44b0cf2f76698519967) | PyTorch DQN and published `uno_agent.pth`. model.py defines a 113→128→128→61 MLP; app.py loads the weights for Streamlit gameplay. | Weights and inference code are available without retraining. A competition agent still needs dependencies, a wrapper and mapping to its custom observation/action representation. No SDK build/run was verified. | Already indexed → unchanged; current checkpoint hash verified. |
| [alexcoder04/uno-player-final](https://github.com/alexcoder04/uno-player-final/tree/1c80183984ded004966fe34d728c562457f78fca) | Yes, it contains neural ML models, but they classify **camera images of card colours/numbers**. HDF5, TensorFlow checkpoint and TFLite files are vision artifacts. main.py chooses gameplay actions with hand-coded rules and random.choice. | Recognition weights can be copied, but they do not supply a learned UNO move-selection policy. The program is a camera/interactive physical-card assistant. Adapting it into a structured-state competition ML agent requires more than wrapping its saved models. | Not indexed → excluded from gameplay-weight scope. |
| [CaffineDuck67/uno-ai-research](https://github.com/CaffineDuck67/uno-ai-research/tree/a27b92013214e8864f76ba6a460392cfdf9db03a) | **Yes: a ten-parameter linear action-value model**, trained through Monte-Carlo self-play/SGD. Published `results/learned_weights.json` is actual learned policy data. Heuristic and ISMCTS agents are also present; those are separate strategies. This is not a DQN. | Strong lightweight reuse candidate: ordinary Python weights and a ready LearnedAgent.load/act implementation; no neural framework or GPU needed. Participants can copy its learned policy without training, but must adapt the custom GameState, features and action protocol. | Missing → one checkpoint added in 1.4.2. |

None is verified as a zero-change competition submission. All three learned-gameplay repositories supply pretrained weights that participants can copy without doing their own training. No root/gameplay Docker recipe was identified in the inspected archives; dsbarik's `.devcontainer/devcontainer.json` is development configuration, not an indexed model checkpoint.

## Code and file evidence

- UnoBot: [agent.py](https://github.com/dav0dea/uno-bot/blob/a6e80f59dd8736f018542ed3b47c00eed98b9e00/agent.py), [example_model.h5](https://github.com/dav0dea/uno-bot/blob/a6e80f59dd8736f018542ed3b47c00eed98b9e00/example_model.h5), and [game limitations](https://github.com/dav0dea/uno-bot/blob/a6e80f59dd8736f018542ed3b47c00eed98b9e00/README.md).
- Deep UNO Arena: [model.py](https://github.com/dsbarik/UNO-RL-Project-/blob/15932ff7ef03a3e9a628d44b0cf2f76698519967/model.py), [app.py](https://github.com/dsbarik/UNO-RL-Project-/blob/15932ff7ef03a3e9a628d44b0cf2f76698519967/app.py), and [uno_agent.pth](https://github.com/dsbarik/UNO-RL-Project-/blob/15932ff7ef03a3e9a628d44b0cf2f76698519967/uno_agent.pth).
- Camera recognition: [dl/camera.py](https://github.com/alexcoder04/uno-player-final/blob/1c80183984ded004966fe34d728c562457f78fca/dl/camera.py), [card class labels](https://github.com/alexcoder04/uno-player-final/blob/1c80183984ded004966fe34d728c562457f78fca/nn/tensorflow/numbers/classes.json), and [rule-based action selection](https://github.com/alexcoder04/uno-player-final/blob/1c80183984ded004966fe34d728c562457f78fca/main.py).
- Linear gameplay policy: [published weights](https://github.com/CaffineDuck67/uno-ai-research/blob/a27b92013214e8864f76ba6a460392cfdf9db03a/results/learned_weights.json), [LearnedAgent features/load/act](https://github.com/CaffineDuck67/uno-ai-research/blob/a27b92013214e8864f76ba6a460392cfdf9db03a/uno/agents/learned.py), and [training updates](https://github.com/CaffineDuck67/uno-ai-research/blob/a27b92013214e8864f76ba6a460392cfdf9db03a/train_learned_agent.py).

## Checkpoint coverage tests

| Case | Result | Method |
| --- | --- | --- |
| Current public UnoBot example_model.h5 | review_required | exact_bytes |
| UnoBot HDF5 numeric datasets repacked, renamed and given new metadata | review_required | same_tensor_values |
| Current public Deep UNO Arena uno_agent.pth | review_required | exact_bytes |
| Deep UNO Arena ZIP recompressed, renamed and metadata changed | review_required | same_pytorch_storage |
| Current published ten-weight linear JSON | review_required | exact_bytes |
| Same linear JSON values with new metadata/formatting and .bin filename | review_required | same_tensor_values |
| Same ten float64 weights exported to NPY | review_required | same_tensor_values |
| Linear checkpoint inside a saved-image fixture under app/weights/policy.bin, with changed caller code | review_required | exact_bytes |
| Same linear feature/shape metadata with numerical weights changed | no_match_in_index | No indexed weight match |

These nine real-payload cases took roughly 0.008–0.015 seconds each in a warm Python process, excluding interpreter/dependency startup. The saved-image case is a Docker-save-format fixture containing the actual public checkpoint, not a built runnable gameplay container.

146 functional tests passed in 4.678 seconds, including cross-format small linear-policy matching and malformed JSON controls. The parser requires a bounded, nonempty finite numeric weight vector and equally sized unique string feature names; it rejects duplicate JSON keys, booleans, nested/object weights, nonfinite values, mismatched features and oversized vectors. Arbitrary JSON is not treated as a verified numerical model. It never evaluates source or reconstructs custom model objects.

## Scope and limits

The updated index contains 51 pinned source records from 46 repositories, 392 selected checkpoint paths and 391 distinct root checkpoint payloads. Many are related training snapshots. Model count does not imply independent model families or exhaustive internet coverage.

CaffineDuck67's tournament CSV/PNG files are experiment outputs and are not indexed as weights. Its MIT license is verified at the pinned repository revision; public availability, rather than license, determines inclusion under the organizer's request.

The original learned_weights.json sits under results/, outside conventional model directories. To scan an unmodified whole checkout, declare `results/learned_weights.json` in submission.json models, or pass that file directly. A participant placing it under weights/ is covered, including changed extensions. The same selection rule applies to UnoBot's and Deep UNO Arena's root-level checkpoint files. Source-code plagiarism and gameplay/contract checks belong to other services.

Tensor comparison preserves dtype and full stored numerical values. Heavily retrained/quantized models, float64-to-float32 conversions of tiny weight vectors, changed feature representations and unsupported formats are not guaranteed to match. A match requires review; no match does not prove originality.

Machine-readable source revisions, archive and checkpoint hashes, previous database membership and nine measured cases: ../chroma_guard/data/uno_candidate_review.json. The audit covers the pinned default-branch archives and available release listings, not all historical/private/external model copies.
