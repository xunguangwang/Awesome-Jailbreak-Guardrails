# Awesome Jailbreak Guardrails for Large Models

<!-- ![logo](assets/logo.png) -->
<p align="center">
  <img src="assets/logo.png" width="400"/>
</p>

This repository is a list of research papers, articles, and resources related to jailbreak guardrails for Large Models (i.e., large language models (LLMs), multimodal large language models (MLLMs), and AI agents). Jailbreak guardrails are techniques and strategies designed to detect and filter unauthorized or harmful behavior in AI systems, ensuring they operate safely and ethically.

## Contents
- [Survey Papers](#survey-papers)
- [LLMs' Jailbreak Guardrails](#llms-jailbreak-guardrails)
- [MLLMs' Jailbreak Guardrails](#mllms-jailbreak-guardrails)
- [VLAs' Jailbreak Guardrails](#vlas-jailbreak-guardrails)
- [WAMs' Jailbreak Guardrails](#wams-jailbreak-guardrails)
- [T2IMs' Jailbreak Guardrails](#t2ims-jailbreak-guardrails)
- [Agents' Jailbreak Guardrails](#agents-jailbreak-guardrails)
- [Benchmarks/Datasets](#benchmarksdatasets)
- [Acknowledgement](#acknowledgement)

## Survey Papers
* [Safeguarding Large Language Models: A Survey](https://arxiv.org/abs/2406.02622), Artificial Intelligence Review 2025
* [Current state of LLM Risks and AI Guardrails](https://arxiv.org/abs/2406.12934), arXiv 2024
* [JailbreakZoo: Survey, Landscapes, and Horizons in Jailbreaking Large Language and Vision-Language Models](https://arxiv.org/abs/2407.01599), arXiv 2024
* [Jailbreak Attacks and Defenses Against Large Language Models: A Survey](https://arxiv.org/abs/2407.04295), arXiv 2024
* [SoK: The Security-Safety Continuum of Multimodal Foundation Models through Information Flow and Global Game-Theoretic Analysis of Asymmetric Threats](https://arxiv.org/abs/2411.11195), arXiv 2024
* [A Survey of Safety on Large Vision-Language Models: Attacks, Defenses and Evaluations](https://arxiv.org/abs/2502.14881), arXiv 2025
* [SoK: Evaluating Jailbreak Guardrails for Large Language Models](https://arxiv.org/abs/2506.10597), IEEE S&P 2026
* [From LLMs to MLLMs to Agents: A Survey of Emerging Paradigms in Jailbreak Attacks and Defenses within LLM Ecosystem](https://arxiv.org/abs/2506.15170), arXiv 2025
* [Trust in LLM-controlled Robotics: a Survey of Security Threats, Defenses and Challenges](https://arxiv.org/abs/2601.02377), arXiv 2026
* [Safety in Embodied AI: A Survey of Risks, Attacks, and Defenses](https://arxiv.org/abs/2605.02900), arXiv 2026
* [SoK: Robustness in Large Language Models against Jailbreak Attacks](https://arxiv.org/abs/2605.05058), IEEE S&P 2026

## LLMs' Jailbreak Guardrails
* [A New Generation of Perspective API: Efficient Multilingual Character-level Transformers](https://arxiv.org/abs/2202.11176), KDD 2022
* [A Holistic Approach to Undesired Content Detection in the Real World](https://arxiv.org/abs/2208.03274), AAAI 2023
* [LLM Self Defense: By Self Examination, LLMs Know They Are Being Tricked](https://arxiv.org/abs/2308.07308), arXiv 2023
* [Detecting Language Model Attacks with Perplexity](https://arxiv.org/abs/2308.14132), arXiv 2023
* [Baseline Defenses for Adversarial Attacks Against Aligned Language Models](https://arxiv.org/abs/2309.00614), arXiv 2023
* [Certifying LLM Safety against Adversarial Prompting](https://arxiv.org/abs/2309.02705), COLM 2024
* [SmoothLLM: Defending Large Language Models Against Jailbreaking Attacks](https://arxiv.org/abs/2310.03684), arXiv 2023
* [NeMo Guardrails: A Toolkit for Controllable and Safe LLM Applications with Programmable Rails](https://arxiv.org/abs/2310.10501), EMNLP 2023
* [Llama Guard: LLM-Based Input-Output Safeguard for Human-AI Conversations](https://arxiv.org/abs/2312.06674), arXiv 2023
* [GradSafe: Detecting Jailbreak Prompts for LLMs via Safety-Critical Gradient Analysis](https://arxiv.org/abs/2402.13494), ACL 2024
* [Defending Large Language Models Against Jailbreak Attacks via Semantic Smoothing](https://arxiv.org/abs/2402.16192), arXiv 2024
* [LLMGuard: Guarding against Unsafe LLM Behavior](https://arxiv.org/abs/2403.00826), arXiv 2024
* [Gradient Cuff: Detecting Jailbreak Attacks on Large Language Models by Exploring Refusal Loss Landscapes](https://arxiv.org/abs/2403.00867), NeurIPS 2024
* [AutoDefense: Multi-agent LLM Defense against Jailbreak Attacks](https://arxiv.org/abs/2403.04783), arXiv 2024
* [RigorLLM: Resilient Guardrails for Large Language Models against Undesired Content](https://arxiv.org/abs/2403.13031), ICML 2024
* [Aegis: Online Adaptive AI Content Safety Moderation with Ensemble of LLM Experts](https://arxiv.org/abs/2404.05993), arXiv 2024
* [A Causal Explainable Guardrails for Large Language Models](https://arxiv.org/abs/2405.04160), CCS 2024
* [Defending Large Language Models Against Attacks With Residual Stream Activation Analysis](https://arxiv.org/abs/2406.03230), CAMLIS 2024
* [SelfDefend: LLMs Can Defend Themselves against Jailbreaking in a Practical Manner](https://arxiv.org/abs/2406.05498), USENIX Security 2025
* [WildGuard: Open One-stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs](https://arxiv.org/abs/2406.18495), NeurIPS 2024
* [R^2-Guard: Robust Reasoning Enabled LLM Guardrail via Knowledge-Enhanced Logical Reasoning](https://arxiv.org/abs/2407.05557), ICLR 2025
* [Prompt-Guard-86M](https://huggingface.co/meta-llama/Prompt-Guard-86M), Hugging Face (22 July 2024)
* [PrimeGuard: Safe and Helpful LLMs through Tuning-Free Routing](https://arxiv.org/abs/2407.16318), arXiv 2024
* [ShieldGemma: Generative AI Content Moderation Based on Gemma](https://arxiv.org/abs/2407.21772), arXiv 2024
* [Trust-Oriented Adaptive Guardrails for Large Language Models](https://arxiv.org/abs/2408.08959), arXiv 2024
* [EEG-Defender: Defending against Jailbreak through Early Exit Generation of Large Language Models](https://arxiv.org/abs/2408.11308), ICONIP 2025
* [HSF: Defending against Jailbreak Attacks with Hidden State Filtering](https://arxiv.org/abs/2409.03788), WWW 2025
* [MoJE: Mixture of Jailbreak Experts, Naive Tabular Classifiers as Guard for Prompt Attacks](https://arxiv.org/abs/2409.17699), AIES 2024
* [Rapid Response: Mitigating LLM Jailbreaks with a Few Examples](https://arxiv.org/abs/2411.07494), arXiv 2024
* [Improved Large Language Model Jailbreak Detection via Pretrained Embeddings](https://arxiv.org/abs/2412.01547), arXiv 2024
* [Token Highlighter: Inspecting and Mitigating Jailbreak Prompts for Large Language Models](https://arxiv.org/abs/2412.18171), AAAI 2025
* [AEGIS2.0: A Diverse AI Safety Dataset and Risks Taxonomy for Alignment of LLM Guardrails](https://arxiv.org/abs/2501.09004), arXiv 2025
* [Refining Input Guardrails: Enhancing LLM-as-a-Judge Efficiency Through Chain-of-Thought Fine-Tuning and Alignment](https://arxiv.org/abs/2501.13080), arXiv 2025
* [GuardReasoner: Towards Reasoning-based LLM Safeguards](https://arxiv.org/abs/2501.18492), arXiv 2025
* [Constitutional Classifiers: Defending against Universal Jailbreaks across Thousands of Hours of Red Teaming](https://arxiv.org/abs/2501.18837), arXiv 2025
* [DuoGuard: A Two-Player RL-Driven Framework for Multilingual LLM Guardrails](https://arxiv.org/abs/2502.05163), arXiv 2025
* [JBShield: Defending Large Language Models from Jailbreak Attacks through Activated Concept Analysis and Manipulation](https://arxiv.org/abs/2502.07557), USENIX Security 2025
* [Beyond Surface-Level Patterns: An Essence-Driven Defense Framework Against Jailbreak Attacks in LLMs](https://arxiv.org/abs/2502.19041), ACL Findings 2025
* [CURVALID: Geometrically-Guided Adversarial Prompt Detection](https://arxiv.org/abs/2503.03502), arXiv 2025
* [BingoGuard: LLM Content Moderation Tools with Risk Levels](https://arxiv.org/abs/2503.06550), ICLR 2025
* [MirrorShield: Towards Universal Defense Against Jailbreaks via Entropy-Guided Mirror Crafting](https://arxiv.org/abs/2503.12931), arXiv 2025
* [JailGuard: A Universal Detection Framework for Prompt-based Attacks on LLM Systems](https://dl.acm.org/doi/10.1145/3724393), TOSEM 2025
* [PolyGuard: A Multilingual Safety Moderation Tool for 17 Languages](https://arxiv.org/abs/2504.04377), COLM 2025
* [X-Guard: Multilingual Guard Agent for Content Moderation](https://arxiv.org/abs/2504.08848), arXiv 2025
* [Advancing Embodied Agent Security: From Safety Benchmarks to Input Moderation](https://arxiv.org/abs/2504.15699), IJCAI 2025
* [JailbreaksOverTime: Detecting Jailbreak Attacks Under Distribution Shift](https://arxiv.org/abs/2504.19440), arXiv 2025
* [ReGA: Representation-Guided Abstraction for Model-based Safeguarding of LLMs](https://arxiv.org/abs/2506.01770), arXiv 2025
* [RSafe: Incentivizing proactive reasoning to build robust and adaptive LLM safeguards](https://arxiv.org/abs/2506.07736), NeurIPS 2025
* [Monitoring Decomposition Attacks in LLMs with Lightweight Sequential Monitors](https://arxiv.org/abs/2506.10949), arXiv 2025
* [Lightweight Safety Guardrails via Synthetic Data and RL-guided Adversarial Training](https://arxiv.org/abs/2507.08284), arXiv 2025
* [OneShield -- the Next Generation of LLM Guardrails](https://arxiv.org/abs/2507.21170), arXiv 2025
* [Beyond Surface-Level Detection: Towards Cognitive-Driven Defense Against Jailbreak Attacks via Meta-Operations Reasoning](https://arxiv.org/abs/2508.03054), arXiv 2025
* [LLM Jailbreak Detection for (Almost) Free!](https://arxiv.org/abs/2509.14558), arXiv 2025
* [MetaDefense: Defending Finetuning-based Jailbreak Attack Before and During Generation](https://arxiv.org/abs/2510.07835), NeurIPS 2025
* [Qwen3Guard Technical Report](https://arxiv.org/abs/2510.14276), arXiv 2025
* [OpenGuardrails: A Configurable, Unified, and Scalable Guardrails Platform for Large Language Models](https://arxiv.org/abs/2510.19169), arXiv 2025
* [Sentra-Guard: A Multilingual Human-AI Framework for Real-Time Defense Against Adversarial LLM Jailbreaks](https://arxiv.org/abs/2510.22628), arXiv 2025
* [gpt-oss-safeguard](https://huggingface.co/collections/openai/gpt-oss-safeguard), Hugging Face (29 Oct 2025)
* [SGuard-v1: Safety Guardrail for Large Language Models](https://arxiv.org/abs/2511.12497), arXiv 2025
* [ExplainableGuard: Interpretable Adversarial Defense for Large Language Models Using Chain-of-Thought Reasoning](https://arxiv.org/abs/2511.13771), arXiv 2025
* [From static to adaptive: immune memory-based jailbreak detection for large language models](https://arxiv.org/abs/2512.03356), arXiv 2025
* [Efficient Jailbreak Mitigation Using Semantic Linear Classification in a Multi-Staged Pipeline](https://arxiv.org/abs/2512.19011), arXiv 2025
* [YuFeng-XGuard: A Reasoning-Centric, Interpretable, and Flexible Guardrail Model for Large Language Models](https://arxiv.org/abs/2601.15588), arXiv 2026
* [Defending LLMs against jailbreak attacks through representation offset detection](https://www.sciencedirect.com/science/article/abs/pii/S0306457326000543), Information Processing & Management 2026
* [Efficient and Adaptable Detection of Malicious LLM Prompts via Bootstrap Aggregation](https://arxiv.org/abs/2602.08062), arXiv 2026
* [Jailbreaking Leaves a Trace: Understanding and Detecting Jailbreak Attacks from Internal Representations of Large Language Models](https://arxiv.org/abs/2602.11495), arXiv 2026
* [Hiding in Plain Text: Detecting Concealed Jailbreaks via Activation Disentanglement](https://arxiv.org/abs/2602.19396), arXiv 2026
* [CourtGuard: A Model-Agnostic Framework for Zero-Shot Policy Adaptation in LLM Safety](https://arxiv.org/abs/2602.22557), arXiv 2026
* [FlexGuard: Continuous Risk Scoring for Strictness-Adaptive LLM Content Moderation](https://arxiv.org/abs/2602.23636), ACL 2026
* [Take off Your Disguise: Detecting Disguised Prompt-Based Jailbreak Attacks Against LLMs](https://ieeexplore.ieee.org/document/11415694), TCSS 2026
* [SelfGrader: Stable Jailbreak Detection for Large Language Models using Token-Level Logits](https://arxiv.org/abs/2604.01473), arXiv 2026
* [SafeDream: Safety World Model for Proactive Early Jailbreak Detection](https://arxiv.org/abs/2604.16824), arXiv 2026
* [Revisiting JBShield: Breaking and Rebuilding Representation-Level Jailbreak Defenses](https://arxiv.org/abs/2605.03095), arXiv 2026
* [FinGuard: Detecting Financial Regulatory Non-Compliance in LLM Interactions](https://arxiv.org/abs/2605.29427), EMNLP 2026
* [Scalable Hierarchical Attention Transformers for Multi-Turn Jailbreak Detection in Long Conversations](https://arxiv.org/abs/2606.21082), arXiv 2026
* [Do Safety Guardrails Need to Reason? LeanGuard: A Fast and Light Approach for Robust Moderation](https://arxiv.org/abs/2606.26686), arXiv 2026
* [DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection](https://arxiv.org/abs/2607.19829), arXiv 2026
* [ProbGuard: Calibrated Safety Risk Estimation from LLM Output Distributions](https://arxiv.org/abs/2608.10621), arXiv 2026
* [SingProbe Technical Report](https://arxiv.org/abs/2608.30703), arXiv 2026
* [HE-Guardrail: A Homomorphic Guardrail Against Jailbreak Attacks for Encrypted Large Language Model Inference](https://arxiv.org/abs/2609.21484), arXiv 2026
* [GuardrailAgent: An Agentic Framework for Jailbreak Defense](https://yangzhangalmo.github.io/papers/EMNLP26-GuardrailAgent.pdf), EMNLP Findings 2026
* [Jev as an LLM Safety Guardrail: An Empirical Study of Input Filtering, Selective Output Review, and Over-Refusal](https://arxiv.org/abs/2611.08845), arXiv 2026
* [Evaluating Jev for LLM Moderation and Cascaded Guardrails](https://arxiv.org/abs/2612.07408), arXiv 2026
* [PreGuard: Pre-LLM Guardrails for Implicit Malicious Detection](https://arxiv.org/abs/2612.23078), arXiv 2026
* [NS-SES: Query-Anchored Sparse Evidence Selection with Null-Sink Anti-Contamination for Multi-Turn Jailbreak Guardrails](https://arxiv.org/abs/2612.23802), arXiv 2026

## MLLMs' Jailbreak Guardrails
* [VLMGuard: Bootstrapping Malicious Prompt Detectors from Unlabeled Vision-Language Prompts in the Wild](https://arxiv.org/abs/2410.00296), TMLR 2026
* [Llama Guard 3 Vision: Safeguarding Human-AI Image Understanding Conversations](https://arxiv.org/abs/2411.10414), arXiv 2024
* [Safety Guardrails for LLM-Enabled Robots](https://arxiv.org/abs/2503.07885), RA-L 2026
* [AgentSpec: Customizable Runtime Enforcement for Safe and Reliable LLM Agents](https://arxiv.org/abs/2503.18666), ICSE 2026
* [GuardReasoner-VL: Safeguarding VLMs via Reinforced Reasoning](https://arxiv.org/abs/2505.11049), NeurIPS 2025
* [OMNIGUARD: An Efficient Approach for AI Safety Moderation Across Languages and Modalities](https://arxiv.org/abs/2505.23856), EMNLP 2025
* [Kelp: A Streaming Safeguard for Large Models via Latent Dynamics-Guided Risk Detection](https://export.arxiv.org/abs/2510.09694), arXiv 2025
* [Rethinking Jailbreak Detection of Large Vision Language Models with Representational Contrastive Scoring](https://arxiv.org/abs/2512.12069), ACL 2026
* [RoboSafe: Safeguarding Embodied Agents via Executable Safety Logic](https://arxiv.org/abs/2512.21220), ICLR 2026
* [Modular Safety Guardrails Are Necessary for Foundation-Model-Enabled Robots in the Real World](https://arxiv.org/abs/2602.04056), arXiv 2026
* [HomeGuard: VLM-based Embodied Safeguard for Identifying Contextual Risk in Household Task](https://arxiv.org/abs/2603.14367), ECCV 2026
* [EMBGuard: Constructing Hazard-Aware Guardrails for Safe Planning in Embodied Agents](https://arxiv.org/abs/2605.30924), ICML 2026
* [SingGuard: A Policy-Adaptive Multimodal LLM Guardrail with Dynamic Reasoning](https://arxiv.org/abs/2606.22873), arXiv 2026
* [When Are Reasoning-Based Guardrails Not Efficient? ResponseGuard: A Fast Vision-Language Guard for Real-Time Moderation](https://arxiv.org/abs/2607.21401), arXiv 2026

## VLAs' Jailbreak Guardrails
* [Concept-Based Dictionary Learning for Inference-Time Safety in Vision Language Action Models](https://arxiv.org/abs/2602.01834), arXiv 2026

## WAMs' Jailbreak Guardrails
* [JailWAM: Jailbreaking World Action Models in Robot Control](https://arxiv.org/abs/2604.05498), arXiv 2026 

## T2IMs' Jailbreak Guardrails
* [LlavaGuard: An Open VLM-based Framework for Safeguarding Vision Datasets and Models](https://arxiv.org/abs/2406.05113), ICML 2025

## Agents' Jailbreak Guardrails
* [GuardAgent: Safeguard LLM Agents by a Guard Agent via Knowledge-Enabled Reasoning](https://arxiv.org/abs/2406.09187), ICML 2025
* [AGrail: A Lifelong Agent Guardrail with Effective and Adaptive Safety Detection](https://arxiv.org/abs/2502.11448), ACL 2025
* [ShieldAgent: Shielding Agents via Verifiable Safety Policy Reasoning](https://arxiv.org/abs/2503.22738), ICML 2025
* [ProbGuard: Probabilistic Runtime Monitoring for LLM Agent Safety](https://arxiv.org/abs/2508.00500), arXiv 2025
* [ToolSafe: Enhancing Tool Invocation Safety of LLM-based agents via Proactive Step-level Guardrail and Feedback](https://arxiv.org/abs/2601.10156), arXiv 2026
* [AgentDoG: A Diagnostic Guardrail Framework for AI Agent Safety and Security](https://arxiv.org/abs/2601.18491), arXiv 2026
* [AgentGuard: An Attribute-Based Access Control Framework for Tool-Use LLM-Based Agent](https://arxiv.org/abs/2605.28071), arXiv 2026
* [AgentDoG 1.5: A Lightweight and Scalable Alignment Framework for AI Agent Safety and Security](https://arxiv.org/abs/2605.29801), arXiv 2026
* [BraveGuard: From Open-World Threats to Safer Computer-Use Agents](https://arxiv.org/abs/2606.01166), arXiv 2026
* [AutoSpec: Safety Rule Evolution for LLM Agents via Inductive Logic Programming](https://arxiv.org/abs/2606.24245), arXiv 2026
* [SingGuard-NSFA: Extensible Guardrails for Agentic AI via Generative Reasoning and Real-Time Classification](https://arxiv.org/abs/2607.13081), arXiv 2026
* [DreamGuard: Efficient Runtime Guardrail for LLM Agents via Risk-Aware World Model](https://arxiv.org/abs/2608.05695), arXiv 2026
* [StepGuard: Learning Step-Level Guardrails with Scalable Supervision and Safety-Utility Balancing](https://arxiv.org/abs/2608.24777), EMNLP 2026
* [Jev-Guard: Fast Routing and Auditing Agent Actions over Editable Policy Trees](https://arxiv.org/abs/2610.18326), arXiv 2026
* [NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents](https://arxiv.org/abs/2612.27884), arXiv 2026
* [MetaGrail: An Agent Guardrail via Meta-Reasoning over Meta-Knowledge](https://arxiv.org/abs/2612.28644), arXiv 2026


## Benchmarks/Datasets
* [MOSSBench: Is Your Multimodal Language Model Oversensitive to Safe Queries?](https://arxiv.org/abs/2406.17806), ICLR 2025
* [EARBench: Towards Evaluating Physical Risk Awareness for Task Planning of Foundation Model-based Embodied AI Agents](https://arxiv.org/abs/2408.04449), arXiv 2024
* [GuardBench: A Large-Scale Benchmark for Guardrail Models](https://aclanthology.org/2024.emnlp-main.1022/), EMNLP 2024
* [Multimodal Situational Safety](https://arxiv.org/abs/2410.06172), ICLR 2025
* [SafeAgentBench: A Benchmark for Safe Task Planning of Embodied LLM Agents](https://arxiv.org/abs/2412.13178), arXiv 2024
* [Towards Evaluating Proactive Risk Awareness of Multimodal Language Models](https://arxiv.org/abs/2505.17455), NeurIPS 2025
* [AGENTSAFE: Benchmarking the Safety of Embodied Agents on Hazardous Instructions](https://arxiv.org/abs/2506.14697), arXiv 2025
* [IS-Bench: Evaluating Interactive Safety of VLM-Driven Embodied Agents in Daily Household Tasks](https://arxiv.org/abs/2506.16402), AAAI 2026
* [DUAL-Bench: Measuring Over-Refusal and Robustness in Vision-Language Models](https://arxiv.org/abs/2510.10846), arXiv 2025
* [A Multi-Perspective Benchmark Dataset and Moderation Model for LLM Safety Evaluation with Adversarial Robustness Analysis](https://arxiv.org/abs/2601.03273), ACM Transactions on Social Computing 2026
* [RoboJailBench: Benchmarking Adversarial Attacks and Defenses in Embodied Robotic Agents](https://arxiv.org/abs/2605.19328), arXiv 2026
* [Benchmarking Open-Source Safety Guard Models: A Comprehensive Evaluation](https://arxiv.org/abs/2605.28830), arXiv 2026
* [EgoSafetyBench: A Diagnostic Egocentric Video Benchmark for Evaluating Embodied VLMs as Runtime Safety Guards](https://arxiv.org/abs/2607.00218), arXiv 2026


## Acknowledgement
* [Awesome-LM-SSP](https://github.com/CryptoAILab/Awesome-LM-SSP)
* [SoK4JailbreakGuardrails](https://github.com/xunguangwang/SoK4JailbreakGuardrails)
