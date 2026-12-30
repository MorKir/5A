## 5A: A Behavioral Agency Index for Evaluating LLM Integrations in Multi-Agent Pathfinding

This repository contains the source code of the core components of the
5A framework and the experimental data supporting the research presented
in the article:

**5A: A Behavioral Agency Index for Evaluating LLM Integrations in Multi-Agent Pathfinding**

The 5A framework assesses the behavioral agency of large language model
(LLM) integrations in pathfinding tasks using five complementary
components:

- **Autonomy (Aut)**
- **Adaptivity (Ada)**
- **Anticipation (Ant)**
- **Intention Alignment (Ali)**
- **Auto-Consistency (Acs)**

## Repository Structure

- `five_a/` - Source code of the core framework components, behavioral
  metrics, classification procedures, reference policies, and
  experimental protocols.
- `logs/` - Experimental logs collected during the evaluation of LLM
  integrations.

## Experimental Data

The experimental dataset comprises 70 JSONL files covering 492 episodes
and 59216 LLM queries across three integration architectures and three
pathfinding scenarios.

| Archive | Description |
|---|---:|
| `logs.zip` | Main evaluation of ten LLMs |
| `logs_envs.zip` | Extended evaluation across three scenarios |
| `logs_hybrid_and_probes.zip` | Hybrid architecture and additional intention probing experiments |
| `logs_tool.zip` | External planner integration experiments |
| `logs_probes_gemma-3-4b.zip` | Additional intention probing for Gemma-3-4B |
| `logs_sb_2k_and_3k.zip` | Classification repeatability experiments |
| `logs_t.zip` | Generation temperature sensitivity experiments |

The logs contain model prompts, raw responses, generation parameters,
token log probabilities, action distributions, parsed actions
and plans.

For a detailed description of the methodology, mathematical formulation,
experimental setup and results, please refer to the accompanying article.
