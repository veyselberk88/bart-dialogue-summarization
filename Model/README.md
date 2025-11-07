# Fine-Tuned Model: facebook/bart-base on SAMSum Dataset

This folder contains instructions for accessing the fine-tuned model weights used in the dialogue summarization project.

Due to GitHub’s file size limits, the trained model is not stored directly in this repository.


##  Download Link (Google Drive)

You can download the full model weights (517 MB zip) from the link below:

[Download **bart_samsum_finetuned.zip**](https://drive.google.com/file/d/1tV--0JuKSyAlp1VVbfEJLaXkeUkOqZm5/view?usp=sharing)
Make sure to unzip the file after download.

## Folder Structure (After Unzipping)

bart_samsum_finetuned/

    -  config.json

    - pytorch_model.bin

    - special_tokens_map.json

    - tokenizer_config.json

    - tokenizer.json

    - vocab.json

## Load the Model in Your Code

After unzipping, use the following code to load the model and tokenizer:

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_path = "path/to/bart_samsum_finetuned"  # update this path as needed

model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)