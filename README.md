# Refining Frontier-Model Trajectory Sketches with Action Expert

*Draft proposal — working title*

## Abstract

Frontier multimodal LLMs can now plan and control robot manipulation zero-shot through tool calls. They are strong at task understanding and weak at the spatial precision that contact requires. Learned visuomotor policies have the opposite profile. We propose a shared-autonomy interface: (1) A frontier model drafts a ***trajectory sketch*** - an end-effector path annotated with discrete manipulation events (grasp, release, rotate in place). (2) A learned ***refinement policy*** turns the spatially imprecise sketch into correct actions based on visual and/or contact observation, while preserving its intent. Because sketches are human-readable and editable, the same interface lets a person inspect or correct the plan before execution. We will test whether this division of labour improves success over executing frontier-model plans directly and over end-to-end VLAs, especially on precision-critical tasks and under visual distribution shift. We will also test whether the policy faithfully follows plans that are already correct.

## 1. Approach

1. **Sketch drafting.** A frontier model receives calibrated multi-view RGB-D observations, its precise placement in the 3D world, and instruction. It outputs a sketch: waypoints in image space with height from measured depth, gripper orientation, and discrete event marks.
2. **Refinement policy.** A generative action policy (language-free) takes the sketech and executes the action step by step. It is trained on demonstrations paired with sketches deliberately corrupted to prevent overreliant.
4. **Shared autonomy.** A human can view and edit the sketch in the same representation before or during execution.

*Open for experiments:* the sketch parameterization, whether the sketch enters as a conditioning input or as an inference-time guidance target, and how corruption is applied to sketches.

## 2. Hypotheses

- **H1 — Refinement Improvement.** The refinement improves success over executing sketch directly. Expectely, with the largest gains on precision-critical tasks.
- **H2 — Faithfulness.** The edit policy follows the route of the sketch rather than memorizing behaviour.
- **H3 — Robustness.** The edit policy works under layout, appearance and task perturbations where end-to-end VLAs degrade.

## 3. Evaluation

- **Benchmarks:** RLBench / Colosseum as the main benchmark (rotation and contact tasks, calibrated multi-view RGB-D, controllable demo generation), plus a LIBERO-Plus subset for comparison with published frontier-model results.
- **Factorized protocol:** run each test case with (a) oracle sketches, (b) planner sketches, and (c) human-edited sketches. This separates policy error from planner error and quantifies the value of human correction.
- **Metrics:** task success; sketch adherence (path distance and event timing); counterfactual-route success on multi-solution tasks; cost and latency.
- **Baselines:**
  - direct execution of planner sketches;
  - a closed-loop frontier-model agent;
  - end-to-end VLAs (e.g., π0.5, SmolVLA);
