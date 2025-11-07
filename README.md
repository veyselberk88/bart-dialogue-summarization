# BART Summarization: A Dialogue Summarization Case Study Using Transformers

## Problem Statement and Business Context

Group chats often become long and hard to follow, especially when many people are active. When users step away
for a few hours, they may return to hundreds of new messages with no easy way to find what matters. Important
updates can get buried under casual chatter, leading to missed information and disengagement.

Multiple studies in 2024–2025 show the scale of this issue: 55% of users report feeling overwhelmed by
notifications as the top reason for digital detox, and 71% uninstall or mute messaging apps due to excessive
notifications. In group chats, high message volume makes it harder to focus, increasing mental load and reducing
productivity by almost 30%. These trends show a clear opportunity to build smarter tools that help users catch up
quickly and stay engaged without the frustration of scrolling through long threads.

**The goal of this project is to create a working summarization model that generates clear, concise summaries of group dialogues using transformer-based models. This enables smarter and faster message catch-up without reading every message.**


## Technical Approach and Methodology

We fine-tuned a transformer based model on the [SAMSum dataset](https://huggingface.co/datasets/knkarthick/samsum), which includes ~16,000 short dialogues with human written summaries.

### Key Steps

1. **Data Exploration & Preprocessing**
   - Removed 476 duplicate dialogues
   - Analyzed word counts, summary lengths, and data structure

2. **Model Architecture**
   - Initially tested a DistilBERT + GPT-2 encoder–decoder setup
   - Switched to **facebook/bart-base** for better compatibility and performance

3. **Training**
   - Used Hugging Face’s **Trainer** API with early stopping
   - Trained in Google Colab due to local hardware limits
   - Key training params: **3 epochs, 5e-5 learning rate, max input/output length = 384/96**

4. **Evaluation**
   - Measured performance on 818 validation samples using ROUGE metrics
   - Conducted sample inference to check real world output quality


## Results and Evaluation

The fine-tuned model produced strong results:

- **ROUGE-1**: 51.61  
- **ROUGE-2**: 27.22  
- **ROUGE-L**: 43.04  

These scores show solid overlap with human written summaries. Generated outputs were fluent and context aware.


## Discussion of Limitations and Future Work

### Limitations
- Colab GPU memory limited training scale (batch size, length, and epochs)
- Could not run larger models like bart-large or T5
- Initial attempts using a custom DistilBERT + GPT‑2 setup failed due to decoding errors and Trainer API compatibility issues under Python 3.12

### Future Work
- Try **bart-large or bart-large-cnn** to boost performance
- Train with larger batch sizes and longer epochs (on better hardware)
- Package the model into an API or web app for user testing

## File Guide

| File | Description |
|------|-------------|
| **README.md** | Main project summary, methods, results, and run instructions |
| **BART_Summarization.ipynb** | Final Jupyter notebook with all steps |
| **Project_Pitch_Text_Summarization.pdf** | Original project proposal and business context |
| **Model/README.md** | Download + load instructions for fine-tuned model |
| **.gitignore** | Standard gitignore for notebooks and checkpoints |

## How to Run the Code

1. Clone the repo  
2. Open **BART_Summarization.ipynb** in Jupyter or VSCode  
3. Run all cells in order (you'll need Python ≥3.10 and **transformers, datasets, evaluate**)

To reproduce the model, follow the training steps in the notebook and save the model using:
```python
model.save_pretrained("your_path")
tokenizer.save_pretrained("your_path")
```


## References

- [SAMSum dataset (Hugging Face)](https://huggingface.co/datasets/knkarthick/samsum)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/index)
- [Hugging Face Evaluate](https://huggingface.co/docs/evaluate/index)
