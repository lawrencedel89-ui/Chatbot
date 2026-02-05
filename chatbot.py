from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "facebook/blenderbot-400M-distill"

# Load model (download on first run and reference local installation for subsequent runs)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Initialize conversation history
conversation_history = []

while True:
    # Step 5.2: Combine conversation history
    history_string = "\n".join(conversation_history)
    
    # Step 5.3: Get input from user
    input_text = input("> ")
    
    # Step 5.4: Tokenize input + history
    inputs = tokenizer.encode_plus(history_string, input_text, return_tensors="pt")
    
    # Step 5.5: Generate model output
    outputs = model.generate(**inputs)
    
    # Step 5.6: Decode output
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    
    # Print chatbot response
    print(response)
    
    # Step 5.7: Update conversation history
    conversation_history.append(input_text)
    conversation_history.append(response)
