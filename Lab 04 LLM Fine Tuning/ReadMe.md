# Lab 04 – LLM Fine-Tuning

## Objective
To explore the fine-tuning process of Large Language Models (LLMs) and understand how model behavior can be adapted using training data and different configurations.

## Implementation
- Explored the fine-tuning workflow.
- Prepared and examined the training dataset.
- Configured the model and training parameters.
- Executed the fine-tuning process.
- Monitored training progress and results.
- Tested the fine-tuned model and examined its output.

## Key Concepts
- Large Language Models (LLMs).
- Dataset preparation.
- Fine-tuning.
- Training configuration.
- Model adaptation.
- Evaluation of generated outputs.

## Results
The fine-tuning experiment was completed, and the resulting model outputs were examined to understand how the training process affected the model's responses.

## Observations
- Dataset quality and structure are important for fine-tuning.
- Training configurations affect model behavior and performance.
- Fine-tuning can help adapt a model to a specific task or dataset.
- Model outputs should be examined to identify limitations and inconsistencies.

## Learning Outcomes
- Understanding the purpose of LLM fine-tuning.
- Preparing data for model training.
- Configuring and executing a training process.
- Monitoring training results.
- Testing and analyzing model outputs.

## Evidence
Screenshots of the dataset, training configuration, training results, and model output are available in:

`Screenshots/Lab_04/`

- `01_dataset.png`
- `02_training_configuration.png`
- `03_training_results.png`
- `04_model_output.png`
# Lab 04 – LLM Fine-Tuning

## Objective
To explore the fine-tuning process of Large Language Models (LLMs) and understand how model behavior can be adapted using training data and different configurations.

## Implementation
- Explored the fine-tuning workflow.
- Prepared and examined the training dataset.
- Configured the model and training parameters.
- Executed the fine-tuning process.
- Monitored training progress and results.
- Tested the fine-tuned model and examined its output.

## Key Concepts
- Large Language Models (LLMs).
- Dataset preparation.
- Fine-tuning.
- Training configuration.
- Model adaptation.
- Evaluation of generated outputs.

## Results

The SmolLM2-360M-Instruct model was fine-tuned using LoRA with 30 training examples over three epochs.

The experiment completed successfully using an NVIDIA GeForce RTX 4050 GPU with CUDA acceleration.

| Metric | Result |
|---|---:|
| Training examples | 30 |
| Evaluation examples | 5 |
| Epochs | 3 |
| Final training loss | 2.6246 |
| Training runtime | 54.28 seconds |
| Trainable parameters | 4,341,760 |
| Trainable parameter percentage | 1.1857% |

The trained LoRA adapter was saved successfully. The base model and fine-tuned model were then compared using five held-out evaluation questions.

## Observations

- LoRA enabled fine-tuning of a small percentage of the model's parameters.
- Training completed successfully with CUDA acceleration.
- The fine-tuned model produced different responses from the base model.
- Some responses became more relevant, while other responses remained incorrect or repetitive.
- The experiment demonstrated that fine-tuning does not automatically guarantee better responses.
- The small dataset and limited evaluation set restrict the conclusions that can be drawn about model performance.

## Learning Outcomes
- Understanding the purpose of LLM fine-tuning.
- Preparing data for model training.
- Configuring and executing a training process.
- Monitoring training results.
- Testing and analyzing model outputs.

## Evidence
Screenshots of the dataset, training configuration, training results, and model output are available in:

`Screenshots/Lab_04/`

- `01_dataset.png`
- `02_training_configuration.png`
- `03_training_results.png`
- `04_model_output.png`
