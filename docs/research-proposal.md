# Towards Deployable Robot Agents: Time and Sim-to-Real Gaps

Dec 24, 2026 · Yiran Liu

## Abstract

We seek to explore a class of visuomotor policy models that serve as a general action expert for off-the-shelf VLMs during robot maneuvers. Recent advancements in the spatial understanding capabilities of VLM generalists have led to discussion on the feasibility of using VLMs to control robots directly. However, the execution interface of these approaches is fundamentally open-loop to the model; the model relies on repeatedly initiating tool calls to move the robot and observing the environment to correct itself, stretching execution time. Handing actions off to a VLA helps, but language is ineffective at describing movements. To address this, we have a VLM draft sparse Cartesian action trajectories with specific keypoints, and label them with action tags such as grasp, place, hover, and wipe. Our action model is trained on paired data of human demonstrations and sparse trajectories, and learns to recover a fine trajectory from live camera images given the rough draft. Sparse keypoints in the dataset are placed according to the demonstrated trajectory, but we introduce spatial misalignments in the trajectories by systematically shifting keypoints away from the ground truth, either all together or individually. This emulates sensor measurement error or a VLM spatial understanding gap, respectively, during real-world rollouts. We will evaluate success and execution time in simulation and on a real arm as the misalignment grows.

## Background and gap

**Thinking dominates execution time.** RUABench keeps the simulation running while the model thinks. GPT-6.3 Astra falls from 28.9% success with the simulator paused to 1.6% in real time, and spends 70.9% of its online time on inference in single-arm runs \[1\]. Contact Harness reports that reasoning takes 84.7% of task time on average \[2\]. HexaShell needs a median of 12 to 19 minutes per RoboDojo episode, depending on the model and run \[3\].

**Faster agents have limited real-world evidence.** The three papers closest to our question are below. None of them reports matched trials in simulation and on a real arm, which is what this proposal adds.

| Work | What it shows | What it leaves open |
| --- | --- | --- |
| [RUABench](https://arxiv.org/abs/2612.25287) \[1\] | Real-time scoring of agents in simulation | Names real hardware and dual-system controllers as future work |
| [RoboLive](https://arxiv.org/abs/2612.15093) \[4\] | Reads targets from VLM attention; 69% of LIBERO-PRO episodes solved within 20 s | Five real tasks, five trials each; no simulated counterpart reported for them |
| [ForceDuplex](https://arxiv.org/abs/2612.36391) \[5\] | VLM steers a 125 Hz force controller without blocking; 90.0% in MuJoCo | Hardware evidence is a supervised deployment, not a statistical test |

**The sim-to-real gap is reported, but not explained.** HexaShell succeeds in 117 of 140 real episodes on 14 tabletop tasks. In its log of daily use, however, all 54 judged attempts at tight-fit parts fail \[3\]. Its real tasks are not matched to its simulated ones. RoboDojo has both a simulated and a real track, but its authors state that they “do not construct one-to-one aligned task pairs” \[6\].

**The gap we target:** we found no study that runs one agent on matched simulated and real tasks and attributes the loss to time, completion judgment, sensing and contact. This comes from a targeted search on December 24, 2026, not a systematic review.

## Experiment plan

### Setup

- **Agent:** HexaShell, which is open source, with one fixed model version throughout.
- **Simulation:** five RoboCasa365 tasks for E1 to E3. RoboCasa365 uses a wheeled robot in kitchens, so E4 needs three tabletop tasks rebuilt in simulation to match the real arm.
- **Task mix:** free-space pick-and-place, an articulated object, and at least one contact task such as wiping or insertion.
- **Metrics:** success within 1, 2, 5, 10 and 20 minutes, median time to completion, false completion claims, and cost per episode.
- **Protocol:** the same seeds in every condition. Success criteria, exclusion rules and the analysis are fixed before the first trial, and every success rate is reported with a 95% confidence interval.
- **Real trials:** the agents with and without the expert run in random order from the same starting layouts, and each trial stops at 20 minutes. A person scores every trial from video without being told which agent ran. Interventions and hardware faults are logged and reported.

### Experiments

| ID | Experiment | Design | Priority |
| --- | --- | --- | --- |
| E1 | Time profile | Run the unmodified agent and log thinking, perception and motion time. Plot success against the wall-clock limit. | Required |
| E2 | Cost of each hidden condition | Five conditions on the same seeds: baseline, time limit, self-declared completion, sensing error, and all three together. | Required |
| E3 | Action expert | Same agent with and without the expert, at baseline and with all conditions on. An ablation makes the expert block the model, to separate overlap from better control. | Core |
| E4 | Paired real trials | Three tabletop tasks built both in simulation and on the arm, with the same 50 starting layouts per task. Running with and without the expert gives 300 real episodes. Compare the real drop with the drop predicted by simulation. | Core |

### Notes

**Time (E2).** In a static scene, letting the clock run changes nothing unless there is a deadline. E2 therefore uses a time limit. Moving objects are left to RUABench.

**Sensing (E2).** We reuse the RealSense-like noise model from our December 14 prototype. Its nominal setting gave a median 3D error of 5 to 15 mm. The levels should be refitted to the real camera before E4.

**Contact (E4).** We do not simulate this gap as a switch, because simulated friction and slip are themselves uncertain. It is what remains between simulation with all conditions on and the real arm, together with any other unmodeled effect.

**Sample size.** E2 has 100 paired episodes per condition (20 seeds on five tasks), enough to detect drops of about 12 to 20 points. E4 has 150 real trials per agent, enough to detect a difference between the two agents of about 10 to 16 points. It measures the gap between simulation and the real arm to within about 11 points either way. Results for a single task, at 50 trials, stay coarse. The detectable differences assume 80% power and that 20% to 50% of pairs disagree.

## Resources and schedule

**Compute.** The simulation work is planned for a Linux laptop with an RTX 5060 (8 GB) and 32 GB of RAM. RoboCasa365 runs MuJoCo physics on the CPU and uses the GPU for rendering. HexaShell also needs a SAM 3 service, and we have not tested whether both fit in 8 GB.

**API cost.** E1 to E3 need about 800 episodes. E4 adds 300 real episodes and 600 matched simulated ones, which cover both agents at baseline and with all conditions on. Published averages on other benchmarks mostly fall between $0.75 and $4 per episode \[7, 8\], which suggests roughly $1,300 to $6,800. E1 will replace this estimate with a measured one.

| Weeks | Work | Decision at the end |
| --- | --- | --- |
| 1 to 2 | E1 | Is thinking the largest share of time on these tasks? If not, the expert targets the wrong cost. |
| 3 to 4 | E2 | Which conditions cost the most? Drop any that cost little. |
| 5 to 7 | E3 | Does the expert raise success within the time limit? If not, revise it before E4. |
| 8 to 13 | E4, on a real arm | Do the simulated losses predict the real ones? |

The schedule is an estimate and assumes that an arm is available by week 8. E4 takes up to 100 robot hours, plus resets.

## Risks

- **Faster models.** If model latency drops sharply, the time result shrinks. The breakdown and the contact result still stand.
- **Weak expert.** The expert may help only on contact tasks. That is still a useful finding if E3 reports results per task.
- **Confounded real gap.** Differences in scene, camera and controller can hide the effects we want. Matched layouts and a measured sensing error reduce this, but do not remove it.

## Open decisions

This draft makes three assumptions that still need confirmation:

- [ ] Execution time and sim-to-real are treated as one question with two measurements, not as two separate contributions.
- [ ] A real arm with a wrist force sensor is available at Waterloo. Without one, RoboDojo’s remote real-robot evaluation \[6\] may be a fallback, but we have not checked whether it accepts agents.
- [ ] An API budget in the range above is acceptable.

## References

1. [RUABench: A Real-Time Dynamic Manipulation Benchmark for Robot-Use Agents](https://arxiv.org/abs/2612.25287), v2, December 2026.
2. [Contact Harness: Enabling VLM Agents to Perform Contact-Rich Manipulation](https://arxiv.org/abs/2611.29377), November 2026.
3. [HexaShell: A Universal Harness for Robot Coding Agents in Simulation and the Real World](https://arxiv.org/abs/2610.23479), v4, December 2026.
4. [RoboLive: Real-Time Robot Manipulation with Vision Language Models through Latent Grounding](https://arxiv.org/abs/2612.15093), December 2026.
5. [ForceDuplex: Full-Duplex Force-Aware Robot Agents that Listen, Feel and Revise While Acting](https://arxiv.org/abs/2612.36391), December 2026.
6. [RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies](https://arxiv.org/abs/2607.04434), v3, July 2026.
7. [What Makes a Good Harness for Robot-Use Agents?](https://arxiv.org/abs/2612.38661), December 2026.
8. [SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulators](https://arxiv.org/abs/2611.34750), November 2026.
