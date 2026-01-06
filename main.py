# Step 1: Install required libraries
!pip install torch transformers datasets accelerate evaluate sentencepiece protobuf sacrebleu pandas scikit-learn --quiet

# Step 2: Import necessary modules
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq
from datasets import Dataset, DatasetDict
import pandas as pd
import json
import requests
from sklearn.model_selection import train_test_split
import evaluate
import numpy as np

# Step 3: Load and prepare your dataset
def load_dataset():
    """Load and prepare the dataset from GitHub URL"""
    url = "https://raw.githubusercontent.com/prantokhaan/math_translator/refs/heads/main/train.json"
    
    # Download the JSON data
    response = requests.get(url)
    data = json.loads(response.text)
    
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame(data)
    
    # Since you want Bengali to English, we'll reverse the columns
    # Your JSON has "en" and "bn", but for bn->en we need bn as source, en as target
    df = df.rename(columns={"bn": "source", "en": "target"})
    
    # Remove any empty entries
    df = df.dropna()
    
    # Split data into train and validation sets (80-20 split)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Convert to HuggingFace Dataset format
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)
    
    # Create DatasetDict
    dataset_dict = DatasetDict({
        "train": train_dataset,
        "validation": val_dataset
    })
    
    return dataset_dict

# Load the dataset
dataset = load_dataset()
print(f"Training samples: {len(dataset['train'])}")
print(f"Validation samples: {len(dataset['validation'])}")
print("\nSample training example:")
print(dataset["train"][0])

# Step 4: Load model and tokenizer
model_name = "ai4bharat/indictrans2-en-indic-dist-200M"

print(f"\nLoading model and tokenizer: {model_name}")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Check device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model = model.to(device)

# Step 5: Preprocess function with special handling for math terms
def preprocess_function(examples):
    """Tokenize and prepare the dataset for the model"""
    # Bengali input (source)
    inputs = examples["source"]
    
    # English output (target)
    targets = examples["target"]
    
    # Tokenize inputs
    model_inputs = tokenizer(
        inputs, 
        max_length=128, 
        truncation=True, 
        padding="max_length"
    )
    
    # Tokenize targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets, 
            max_length=128, 
            truncation=True, 
            padding="max_length"
        )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# Apply preprocessing to the dataset
print("\nTokenizing dataset...")
tokenized_datasets = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=dataset["train"].column_names
)

# Step 6: Define data collator
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)

# Step 7: Define metrics for evaluation
def compute_metrics(eval_pred):
    """Compute BLEU score and other metrics"""
    predictions, labels = eval_pred
    predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
    
    # Decode predictions
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    
    # Decode labels (replace -100 with pad_token_id)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Compute BLEU score
    bleu = evaluate.load("bleu")
    result = bleu.compute(predictions=decoded_preds, references=[[ref] for ref in decoded_labels])
    
    # Compute exact match
    exact_matches = sum(1 for pred, ref in zip(decoded_preds, decoded_labels) if pred.strip() == ref.strip())
    exact_match_rate = exact_matches / len(decoded_preds)
    
    return {
        "bleu": result["bleu"],
        "exact_match": exact_match_rate,
    }

# Step 8: Set up training arguments
training_args = Seq2SeqTrainingArguments(
    output_dir="./indictrans2-bn-en-math-translator",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    weight_decay=0.01,
    save_total_limit=3,
    num_train_epochs=10,
    predict_with_generate=True,
    fp16=torch.cuda.is_available(),
    logging_dir="./logs",
    logging_steps=10,
    load_best_model_at_end=True,
    metric_for_best_model="bleu",
    greater_is_better=True,
    report_to="none",  # Change to "wandb" if you want to use Weights & Biases
    push_to_hub=False,  # Set to True if you want to push to HuggingFace Hub
)

# Step 9: Create trainer
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# Step 10: Train the model
print("\nStarting training...")
trainer.train()

# Step 11: Save the fine-tuned model
print("\nSaving fine-tuned model...")
trainer.save_model("./indictrans2-bn-en-math-finetuned")
tokenizer.save_pretrained("./indictrans2-bn-en-math-finetuned")

# Step 12: Test the fine-tuned model
def translate_text(model, tokenizer, bengali_text):
    """Translate Bengali text to English using the fine-tuned model"""
    # Tokenize input
    inputs = tokenizer(
        bengali_text,
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding=True
    ).to(device)
    
    # Generate translation
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=128,
            num_beams=5,
            early_stopping=True
        )
    
    # Decode output
    translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return translated_text

# Test with some examples from your dataset
print("\n" + "="*50)
print("Testing the fine-tuned model:")
print("="*50)

test_examples = [
    "দুইটি ক্রমিক ধনাত্বক পূর্ণসঙ্খ্যার গুণফল ১০৭১২ হলে, ছোট সংখ্যাটির উৎপাদক কয়টি?",
    "তাহমিদ, জ্যোতি ও নিলয় একটি মজার কার্ড গেম খেলছে যেখানে A-J পর্যন্ত নামে লেখা। প্রতিটি নামের কার্ড ৪টি ভিন্ন রঙের করে মোট ৪০ টি কার্ড রয়েছে। খেলার নিয়মে প্রত্যেকে ২ টি করে কার্ড নিবে এবং ২ টি কার্ড একই নামের হলে সে পয়েন্ট পাবে। প্রথমে তাহমিদ ও নিলয় ২ টি কোকরে কার্ড নিলো এবং দেখলো ৪টি কার্ডই ভিন্ন ভিন্ন। এখন জ্যোতির পয়েন্ট পাওয়ার সম্ভাবনাকে m/n আকারে লেখা যায়, যেখানে m ও n পরস্পর সহমৌলিক সংখ্যা। m+n এর মান কত?",
    "একটি গুণোত্তর ধারার তিনটি ক্রমিক পদের সমষ্টি ২৪(৪/৫) এবং গুণফল ৬৪। সাধারণ অনুপার ১/৫ হলে ধারাটির অসীমতক সমষ্টি নির্ণয় করো।"
]

for i, example in enumerate(test_examples):
    print(f"\nTest Example {i+1}:")
    print(f"Bengali: {example}")
    translation = translate_text(model, tokenizer, example)
    print(f"English: {translation}")
    print("-" * 50)

# Step 13: Evaluate on validation set
print("\n" + "="*50)
print("Final Evaluation on Validation Set:")
print("="*50)

eval_results = trainer.evaluate()
print(f"\nEvaluation Results:")
for key, value in eval_results.items():
    print(f"{key}: {value:.4f}")

# Step 14: Optional - Create a translation pipeline for easy use
from transformers import pipeline

translation_pipeline = pipeline(
    "translation",
    model=model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1
)

# Save the pipeline
import joblib
joblib.dump(translation_pipeline, "bn_en_math_translation_pipeline.pkl")

print("\n" + "="*50)
print("Training completed successfully!")
print("="*50)
print(f"\nModel saved to: ./indictrans2-bn-en-math-finetuned")
print(f"Pipeline saved to: bn_en_math_translation_pipeline.pkl")
print(f"\nTo use the model for inference:")
print("""
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Load fine-tuned model
model_path = "./indictrans2-bn-en-math-finetuned"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

def translate_bengali_to_english(text):
    inputs = tokenizer(text, return_tensors="pt", max_length=128, truncation=True)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=128)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Example usage
bengali_text = "তোমার প্রশ্নের উত্তর দিতে পেরে আমি আনন্দিত"
english_translation = translate_bengali_to_english(bengali_text)
print(f"Translation: {english_translation}")
""")