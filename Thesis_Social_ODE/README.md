# Social ODE – Multi-Agent Trajectory Forecasting

**Diploma thesis | Research in progress**

Department of Computer Engineering and Informatics (CEID), University of Patras  
Konstantinos Mpakasetas | Started in August 2026

## Research Overview

This thesis investigates the modeling of social interaction dynamics and the prediction of future trajectories in multi-agent systems using Neural Ordinary Differential Equations (Neural ODEs).

The objective is to understand how the motion of individual agents depends on their own state, their observed movement history and their interactions with other agents. The research explores continuous-time neural dynamics and learned representations for modeling these relationships, with an emphasis on the experimental assessment of social interaction mechanisms.

The work progresses from controlled simulations and small-scale neural models to increasingly complex multi-agent forecasting experiments, drawing inspiration from the research paper *Social ODE: Multi-agent Trajectory Forecasting with Neural Ordinary Differential Equations*.

## Research and Implementation

- Development of interactive multi-agent simulations with deterministic motion and social interaction dynamics.
- Implementation and training of Neural ODE models in PyTorch to learn continuous-time trajectories.
- Comparison of direct differentiation through an ODE solver and adjoint-based gradient computation.
- Investigation of social and non-social modeling approaches to assess the contribution of inter-agent interactions.
- Exploration of Transformer-based spatial and temporal attention combined with latent representations and continuous-time dynamics.
- Controlled ablation experiments to investigate the contribution of individual model components.
- Evaluation and visualization of predicted trajectories, forecasting errors and model behavior.

## Project Structure

| Directory | Research stage |
| --- | --- |
| [social_ode_pygame_v01](social_ode_pygame_v01/) | Interactive simulation of deterministic ODE-based motion and social forces. |
| [social_ode_neural_ode_v02](social_ode_neural_ode_v02/) | Initial Neural ODE experiments and comparison of direct and adjoint differentiation. |
| [social_ode_multiagent_v03](social_ode_multiagent_v03/) | Multi-agent forecasting with social and non-social dynamics. |
| [social_ode_controlled_ablation_v041](social_ode_controlled_ablation_v041/) | Controlled experiments on Transformer-based latent dynamics and the contribution of spatial, temporal and social components. |
| [social_ode_validation](social_ode_validation/) | Validation and experimental analysis of model behavior. |
| [social_ode_complex_v05](social_ode_complex_v05/) | Ongoing investigations of more complex multi-agent motion scenarios. |

## Evaluation Methodology

Forecasting performance is analyzed on held-out scenarios using trajectory visualizations and quantitative metrics:

- **Average Displacement Error (ADE):** mean Euclidean distance between predicted and ground-truth positions over the forecast horizon.
- **Final Displacement Error (FDE):** Euclidean distance between predicted and ground-truth positions at the final forecast step.

Social and non-social baselines and controlled ablations are compared to investigate the architectural components responsible for forecasting performance. The focus is not solely on minimizing error but also on understanding the contribution and limitations of each modeling choice.

## Technologies

- **Python** – simulation, data preparation and experimental development
- **PyTorch** – neural networks, optimization and deep learning experiments
- **Neural ODEs** – continuous-time neural dynamics and numerical integration
- **Transformers and attention mechanisms** – spatial and temporal representation learning
- **Pygame** – interactive multi-agent simulation
- **Matplotlib** – trajectory visualization and experimental analysis
- **VS Code, Git and Linux** – development and version control

## Relevance to Computer Vision and Vision AI

Trajectory forecasting is relevant to applications such as pedestrian motion prediction, multi-object tracking-based analysis, intelligent surveillance and autonomous systems. This thesis focuses on reasoning about agent motion and interactions from trajectory histories, a complementary capability to computer vision pipelines that estimate object locations and tracks from images or video.

The current implementation is a trajectory-modeling research project, not an end-to-end video-based perception or production deployment system.

## Current Status

The thesis is ongoing. The next research stage focuses on evaluating the models in more challenging motion scenarios and with larger numbers of interacting agents, followed by further validation and development of the research contribution.

The experiments currently focus on controlled research settings. Any included results should be interpreted in the context of their specific experimental configurations rather than as evidence of generalization to real-world video data.

